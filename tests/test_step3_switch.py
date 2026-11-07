from celebaflow.step3_switch import schedules, switched


def test_switched_uses_before_then_after():
    v = switched(lambda x, t: "before", lambda x, t: "after", 0.4)
    assert [v(None, t) for t in (0.0, 0.39, 0.4, 0.99)] == ["before", "before", "after", "after"]


def test_schedules_share_pure_end_points():
    cells = schedules([0.5])
    assert cells == [("joint_early", 0.0), ("joint_early", 0.5), ("joint_early", 1.0), ("joint_late", 0.5)]
