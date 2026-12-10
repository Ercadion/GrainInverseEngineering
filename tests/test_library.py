"""형상 DB 매칭 — 무차원화, 조립, 준정상 채점, 미세조절 회계."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
torch.set_default_dtype(torch.float64)

from gre.library.build import N_MODES_MAX, entry_tables, family_grid  # noqa: E402
from gre.library.match import (Library, _rate, compose_tables,         # noqa: E402
                               load_library, match, quasi_steady_curves,
                               required_ab)
from gre.optimize.constraints import ManufacturingLimits, ThroatSpec    # noqa: E402
from gre.optimize.forward import DiffMotor, resample                    # noqa: E402
from gre.optimize.loss import Target, Tolerances                        # noqa: E402

N = 61          # 시험용 거친 격자 — 성질은 격자와 무관하다


def _star(k, r_hat, al):
    a = np.zeros(N_MODES_MAX)
    a[k - 1] = al * r_hat
    return a


def _mini_lib(entries, n_grid=N):
    res = [entry_tables(r, a, np.zeros(N_MODES_MAX), n_grid=n_grid) for r, a in entries]
    return Library(family=np.array(["x"] * len(entries)), k=np.zeros(len(entries), int),
                   r0_hat=np.array([e[0] for e in entries]),
                   a_hat=np.stack([e[1] for e in entries]),
                   b_hat=np.zeros((len(entries), N_MODES_MAX)),
                   label=np.array([f"e{i}" for i in range(len(entries))]),
                   w_hat_max=np.array([r[0] for r in res]),
                   p_hat=np.stack([r[1] for r in res]),
                   a_end_hat=np.stack([r[2] for r in res]),
                   n_grid=n_grid, eps_cells=1.5, version=1)


def test_scale_invariance_is_exact():
    """무차원 표는 케이스 크기와 무관하다 — 격자가 칸 단위로 정의돼 있어서."""
    a = _star(5, 0.45, 0.3)
    w1, p1, e1 = entry_tables(0.45, a, np.zeros(N_MODES_MAX), n_grid=N, d_ref=2.0)
    w2, p2, e2 = entry_tables(0.45, a, np.zeros(N_MODES_MAX), n_grid=N, d_ref=73.0)
    assert abs(w1 - w2) < 1e-12
    assert np.abs(p1 - p2).max() < 1e-10
    assert np.abs(e1 - e2).max() < 1e-10


@pytest.mark.parametrize("d, lengths, ends", [(60.0, [95.0], True),
                                              (44.0, [74.0, 74.0, 74.0], True),
                                              (50.0, [40.0, 80.0], False)])
def test_composed_tables_match_the_forward_model(d, lengths, ends):
    """조립한 A_b(w)·V(w) 가 `DiffMotor.tables` 와 같다 (보간 오차 수준).

    DB 와 **같은 격자(121)** 에서 잰다. 거친 격자(61)에서는 둘레가 격자
    양자화로 톱니져서 128 점 표가 그 톱니를 덜 잡아 국소 2.6 % 까지 벌어진다 —
    DB 를 만든 격자에서는 0.5 % 안이다.
    """
    lib = _mini_lib([(0.40, np.zeros(N_MODES_MAX)), (0.45, _star(6, 0.45, 0.4))],
                    n_grid=121)
    m = DiffMotor(d_outer=d, n_grid=121, n_w=200, ends_burn=ends)
    R = d / 2
    w, ab, vol = compose_tables(lib, R, lengths, ends, n_w=200)
    for i in range(len(lib)):
        with torch.no_grad():
            wt, abt, vt, _ = m.tables(torch.tensor(lib.r0_hat[i] * R),
                                      torch.tensor(lib.a_hat[i] * R),
                                      torch.tensor(lib.b_hat[i] * R), lengths)
        assert abs(w[i, -1] - float(wt[-1])) < 1e-9
        abi = np.interp(wt.numpy(), w[i], ab[i])
        assert np.abs(abi - abt.numpy())[:-2].max() / float(abt.max()) < 0.01
        assert abs(vol[i, 0] / float(vt[0]) - 1.0) < 1e-9


def test_numpy_rate_equals_the_torch_rate():
    m = DiffMotor(d_outer=60.0, n_grid=N)
    p = np.geomspace(0.05, 15.0, 400)
    rt = m.br.rate(torch.as_tensor(p)).numpy()
    assert np.abs(_rate(m, p) / rt - 1.0).max() < 1e-12


def test_inverse_map_recovers_the_burn_area_it_was_made_from():
    """준정상 정방향 → `required_ab` 역변환이 같은 A_b(w) 를 돌려준다."""
    lib = _mini_lib([(0.40, _star(3, 0.40, 0.3))])
    m = DiffMotor(d_outer=60.0, n_grid=N)
    w, ab, _ = compose_tables(lib, 30.0, [95.0], True)
    t, p, f, eps = quasi_steady_curves(m, w, ab, 80.0)
    req = required_ab(m, t[0], f[0], 80.0, eps_ratio=float(eps[0]))
    win = req["window"]
    assert np.abs(req["p"][win] / p[0][win] - 1.0).max() < 1e-6   # P 역산 (같은 ε)
    # ε 를 주지 않으면 역변환이 스스로 고른다 — 대표압 규약이 조금 달라 0.3 % 안
    req2 = required_ab(m, t[0], f[0], 80.0)
    assert np.abs(req2["p"][win] / p[0][win] - 1.0).max() < 3e-3
    ab_at = np.interp(req["w"][win], w[0], ab[0])
    assert np.abs(req["ab"][win] / ab_at - 1.0).max() < 0.01      # A_b 역산


def test_family_grid_is_geometrically_valid():
    g = family_grid(quick=True)
    assert {e[0] for e in g} == {"circle", "star1", "star2"}
    th = np.linspace(0, 2 * np.pi, 512, endpoint=False)
    for fam, k, r0, a, b, _ in g:
        kk = np.arange(1, a.size + 1)[:, None]
        r = r0 + (a[:, None] * np.cos(kk * th)).sum(0)
        assert r.min() > 0 and r.max() < 1.0


@pytest.fixture(scope="module")
def roundtrip_target():
    """DB 족 안의 형상(3-로브)에서 ODE 로 만든 목표 + 그 조건."""
    m = DiffMotor(d_outer=60.0, n_grid=N, n_w=200, h_max=10e-3)
    with torch.no_grad():
        t, p, f, _ = m.simulate(torch.tensor(11.0), torch.tensor([0, 0, 2.2]),
                                torch.zeros(3), [95.0], torch.tensor(78.0))
    g = torch.linspace(0.0, float(t[-1]), 200)
    tg = Target(t=g, f=resample(t, f, g), p=resample(t, p, g))
    return m, tg, ThroatSpec.fixed(2.0 * np.sqrt(78.0 / np.pi))


def test_match_finds_close_and_diverse_candidates(roundtrip_target):
    m, tg, th = roundtrip_target
    res = match(tg, m, [95.0], th, ManufacturingLimits(), Tolerances(), top_k=3)
    c = res["candidates"]
    assert len(c) == 3
    assert c[0].worst_gap_pp == 0.0                    # 1 등은 10 % 사양 안
    assert c[0].man_ok
    assert len({(x.family, x.k) for x in c}) == 3      # 구조가 다른 씨앗
    assert all(x.a_throat == pytest.approx(78.0) for x in c)   # 고정 목 준수
    assert not res["far"]


def test_band_throat_scans_inside_the_band(roundtrip_target):
    m, tg, _ = roundtrip_target
    th = ThroatSpec.band(8.0, 12.0)
    res = match(tg, m, [95.0], th, top_k=2)
    lo, hi = th.bounds_mm2
    assert all(lo - 1e-9 <= c.a_throat <= hi + 1e-9 for c in res["candidates"])


def test_stage_a_keeps_frozen_modes_at_zero(roundtrip_target):
    """족 파라미터 단계는 그 족이 쓰지 않는 모드를 정확히 0 에 둔다."""
    from gre.library.refine import _design_vars
    from gre.optimize.runner import optimize
    m, tg, th = roundtrip_target
    tol = Tolerances(shape=0.001, impulse=0.001, f_max=0.001,
                     p_shape=0.001, p_max=0.001)           # 집합 진입으로 멈추지 않게
    a0 = np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.3])
    dv = _design_vars(11.0, a0, np.zeros(6), 78.0, [95.0], trainable=[3, 6])
    dv, hist = optimize(m, dv, tg, iters=3, verbose=False, tol=tol, throat=th)
    a, b = dv.a.detach().numpy(), dv.b.detach().numpy()
    for j in (0, 1, 3, 4):
        assert a[j] == 0.0 and b[j] == 0.0
    assert a[2] != 2.0                                        # 열린 모드는 움직였다


def test_library_search_respects_the_total_budget(roundtrip_target):
    from gre.library.refine import library_search
    m, tg, th = roundtrip_target
    tol = Tolerances(shape=0.001, impulse=0.001, f_max=0.001,
                     p_shape=0.001, p_max=0.001)
    res = library_search(m, tg, tol=tol, lengths=(95.0,), throat=th, top_k=2,
                         iters=4, verbose=False)
    assert res["iters_total"] <= 4
    assert len(res["family"]) == 2
    for r in res["family"]:
        assert sum(s["iters_used"] for s in r["stages"]) == r["iters_used"]
        assert r["a_throat"] == pytest.approx(78.0)


def test_default_library_file_loads():
    lib = load_library()
    assert len(lib) > 1000
    assert lib.p_hat.shape == lib.a_end_hat.shape
    assert set(np.unique(lib.family)) == {"circle", "star1", "star2"}


def test_far_warning_names_the_manufacturing_limit(roundtrip_target):
    """곡선을 맞추는 형상이 전부 장약 한계에 걸리면 경고가 **그 이유**를 말한다."""
    m, tg, th = roundtrip_target
    res = match(tg, m, [95.0], th, ManufacturingLimits(mass_max=60.0), Tolerances(),
                top_k=2, thin_check=False)
    assert res["far"]
    assert res["best_gap_any_pp"] <= 10.0
    assert "장약 질량" in res["far_reason"]


def test_rate_scale_and_fixed_expansion():
    """연소속도 배율 k 는 r 전체를 k 배, 고정 팽창비는 정방향·준정상 모두에 쓰인다."""
    from gre.library.match import _eps_opt, _rate
    m1 = DiffMotor(d_outer=40.0, n_grid=61, n_w=80)
    mk = DiffMotor(d_outer=40.0, n_grid=61, n_w=80, rate_scale=0.7, expansion_ratio=8.0)
    p = np.array([0.5, 1.2, 2.0, 5.0, 8.0])
    assert np.allclose(_rate(mk, p), 0.7 * _rate(m1, p), rtol=1e-12)
    assert torch.allclose(mk.br.rate(torch.tensor(p)), 0.7 * m1.br.rate(torch.tensor(p)))
    assert _eps_opt(mk, 2.0) == 8.0 and _eps_opt(m1, 2.0) != 8.0
    with torch.no_grad():
        *_, d = mk.simulate(torch.tensor(7.75), torch.zeros(1), torch.zeros(1), [60.0],
                            torch.tensor(86.4))
    assert d["expansion_ratio"] == 8.0


def _q1d_run(**kw):
    m = DiffMotor(d_outer=40.0, n_grid=61, n_w=100, rate_scale=0.7, expansion_ratio=8.0,
                  **kw)
    with torch.no_grad():
        t, p, f, d = m.simulate(torch.tensor(7.75), torch.zeros(1), torch.zeros(1),
                                [60.0, 60.0], torch.tensor(86.4))
    return t.numpy(), p.numpy(), f.numpy(), d


def test_quasi_1d_reduces_to_0d_and_conserves_mass():
    """점화 전파·침식연소를 끄면(극소값) 0-차원과 같고, 켜도 ∫P dt(= 질량·c*/A_t)는 보존."""
    t0, p0, _, _ = _q1d_run()
    t1, p1, _, _ = _q1d_run(ignition_time=1e-5)
    assert abs(p1.max() / p0.max() - 1) < 2e-3
    ip0 = np.trapezoid(p0, t0)
    for kw in (dict(ignition_time=0.4), dict(erosive_alpha=3e-5),
               dict(ignition_time=0.3, erosive_alpha=3e-5)):
        t, p, _, _ = _q1d_run(**kw)
        assert abs(np.trapezoid(p, t) / ip0 - 1) < 0.01, kw


def test_quasi_1d_physics_direction():
    """점화 전파는 초기 압력 상승을 늦추고, 침식연소는 초기 압력을 올린다."""
    t0, p0, _, _ = _q1d_run()
    ti, pi_, _, _ = _q1d_run(ignition_time=0.4)
    te, pe, _, _ = _q1d_run(erosive_alpha=3e-5)
    at = lambda t, p, x: np.interp(x, t, p)
    assert at(ti, pi_, 0.15) < 0.9 * at(t0, p0, 0.15)
    assert at(te, pe, 0.3) > 1.05 * at(t0, p0, 0.3)


def test_quasi_1d_is_differentiable():
    m = DiffMotor(d_outer=40.0, n_grid=61, n_w=100, ignition_time=0.2, erosive_alpha=2e-5)
    r0 = torch.tensor(7.5, requires_grad=True)
    _, p, _, _ = m.simulate(r0, torch.zeros(1), torch.zeros(1), [60.0], torch.tensor(86.4))
    p.max().backward()
    assert r0.grad is not None and torch.isfinite(r0.grad) and r0.grad.abs() > 0


def test_web_sigma_conserves_mass_and_softens_tailoff():
    """웹 두께 편차: 초기 질량·∫P dt 보존, 테일오프(최대압 90 % → 10 %)가 길어진다."""
    t0, p0, _, _ = _q1d_run()
    t1, p1, _, d1 = _q1d_run(web_sigma=1.0)
    assert abs(np.trapezoid(p1, t1) / np.trapezoid(p0, t0) - 1) < 0.01

    def tail(t, p):
        i = int(np.argmax(p))
        after = slice(i, None)
        hi = t[after][np.where(p[after] < 0.9 * p.max())[0][0]]
        lo = t[after][np.where(p[after] < 0.1 * p.max())[0][0]]
        return lo - hi
    assert tail(t1, p1) > 1.5 * tail(t0, p0)
    assert len(d1["w_traj"]) == len(t1)


def test_evaluate_uses_quasi_1d_web_trajectory():
    """준 1-차원 진단의 웹 궤적이 판정자(`evaluate`)의 모양 창에 쓰인다."""
    from gre.optimize.loss import LossWeights
    from gre.optimize.runner import DesignVars, evaluate
    m = DiffMotor(d_outer=40.0, n_grid=61, n_w=100, rate_scale=0.7, ignition_time=0.3)
    dv = DesignVars(r0=torch.tensor(7.75), a=torch.zeros(1), b=torch.zeros(1),
                    a_throat=torch.tensor(86.4), lengths=[60.0])
    with torch.no_grad():
        t, p, f, _ = m.simulate(dv.r0, dv.a, dv.b, dv.lengths, dv.a_throat)
        tgt = Target(t=t, f=f, p=p)
        _, rep, _ = evaluate(m, dv, tgt, ManufacturingLimits(), LossWeights(),
                             tol=Tolerances())
    assert rep["rms_shape_pct"] < 1e-3 and rep["I_err_pct"] < 1e-3


def test_throat_growth_lowers_late_pressure_and_keeps_zero_path():
    """노즐목 증가 g>0: 뒤쪽 압력이 낮아지고 정점이 당겨진다. g=0 은 기존 경로와 같다."""
    import torch
    from gre.optimize.forward import DiffMotor
    kw = dict(d_outer=40.0, n_grid=81, expansion_ratio=8.0, ignition_time=0.2)
    lengths = [74.0] * 3
    out = {}
    for g in (0.0, 0.1):
        m = DiffMotor(throat_growth=g, **kw)
        with torch.no_grad():
            t, p, f, _ = m.simulate(torch.tensor(7.75), torch.zeros(1), torch.zeros(1),
                                    lengths, torch.tensor(86.4))
        out[g] = (t.numpy(), p.numpy(), f.numpy())
    (t0, p0, _), (t1, p1, _) = out[0.0], out[0.1]
    late = 0.6 * t0[np.argmax(p0)] + 0.4 * t0[-1]
    assert np.interp(late, t1, p1) < np.interp(late, t0, p0)
    assert t1[np.argmax(p1)] <= t0[np.argmax(p0)] + 1e-9
    assert DiffMotor(d_outer=40.0, throat_growth=0.05).quasi_1d
    assert not DiffMotor(d_outer=40.0).quasi_1d       # 기본값은 0-차원 경로 그대로


def test_shape_preserving_refine_keeps_the_matched_shape(roundtrip_target):
    """기본 미세조절은 형상을 유지한다: 원형은 원형으로, 스타는 테두리 이동 → 로브 깊이만.
    자유 형상(모든 모드)은 free_shape=True 일 때만 열린다."""
    from gre.library.refine import library_search
    m, tg, th = roundtrip_target
    tol = Tolerances(shape=0.001, impulse=0.001, f_max=0.001,
                     p_shape=0.001, p_max=0.001)           # 끝까지 못 들어가게
    res = library_search(m, tg, tol=tol, lengths=(95.0,), throat=th, top_k=2,
                         iters=6, verbose=False)
    for r in res["family"]:
        names = [s["stage"] for s in r["stages"]]
        assert "B" not in names
        assert names[0] == "O"
        assert r["shape_note"] and "부족" in r["shape_note"]
        if r["seed_family"] == "circle":
            assert np.all(r["a"] == 0.0) and np.all(r["b"] == 0.0)
            assert names == ["O"]
    res_f = library_search(m, tg, tol=tol, lengths=(95.0,), throat=th, top_k=1,
                           iters=6, free_shape=True, verbose=False)
    assert res_f["family"][0]["stages"][-1]["stage"] == "B"
    assert res_f["family"][0]["shape_note"] is None


def test_offset_stage_moves_only_r0(roundtrip_target):
    """단계 O 는 모드 계수를 정확히 그대로 두고 r₀ 만 움직인다 (테두리 이동)."""
    from gre.library.refine import _design_vars
    from gre.optimize.runner import optimize
    m, tg, th = roundtrip_target
    tol = Tolerances(shape=0.001, impulse=0.001, f_max=0.001,
                     p_shape=0.001, p_max=0.001)
    a0 = np.array([0.0, 0.0, 2.0, 0.0])
    dv = _design_vars(9.0, a0, np.zeros(4), 78.0, [95.0], trainable=[])
    dv, _ = optimize(m, dv, tg, iters=3, verbose=False, tol=tol, throat=th)
    assert np.array_equal(dv.a.detach().numpy(), a0)
    assert np.all(dv.b.detach().numpy() == 0.0)
    assert float(dv.r0.detach()) != 9.0


def test_simple_first_prefers_circle_within_tie_band():
    """사양 거리가 1 등과 tie_pp 안이면 원형이 얕은 스타보다 앞선다; 밖이면 그대로."""
    from gre.library.match import _simple_first, load_library
    lib = load_library()
    circ = int(np.flatnonzero(lib.family == "circle")[0])
    star = int(np.flatnonzero(lib.family == "star2")[0])
    n = len(lib)
    sc = {"worst_gap_pp": np.zeros(n), "ss": np.ones(n), "man_ok": np.ones(n, bool)}
    sc["ss"][star] = 0.5                      # 스타가 제곱합으로는 앞선다
    assert _simple_first([star, circ], sc, lib, 1.0)[0] == circ
    sc["worst_gap_pp"][circ] = 2.0            # 원형이 2 %p 더 멀면 동점이 아니다
    assert _simple_first([star, circ], sc, lib, 1.0)[0] == star
    sc["man_ok"][circ] = False
    sc["worst_gap_pp"][circ] = 0.0            # 제작 불가 원형은 앞에 서지 않는다
    assert _simple_first([star, circ], sc, lib, 1.0)[0] == star
