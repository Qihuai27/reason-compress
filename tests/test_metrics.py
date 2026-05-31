from pntd.metrics.hotpot_metrics import answer_f1, hotpot_metrics, support_scores


def test_answer_f1_normalizes_articles_and_case():
    assert answer_f1("The Paris", "paris") == 1.0


def test_support_scores_exact_and_partial():
    em, f1 = support_scores([("A", 0), ("B", 0)], [("A", 0), ("C", 0)])
    assert em == 0.0
    assert f1 == 0.5


def test_hotpot_joint_metrics():
    metrics = hotpot_metrics(
        answer_pred="Paris",
        answer_gold="Paris",
        support_pred=[("A", 0)],
        support_gold=[("A", 0)],
    )
    assert metrics["joint_em"] == 1.0
    assert metrics["joint_f1"] == 1.0
