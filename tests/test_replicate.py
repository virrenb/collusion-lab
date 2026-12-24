from replicate_calvano import SESSIONS, file_name


def test_trial_runs_do_not_overwrite_the_full_results():
    assert file_name(SESSIONS) == "replication.csv"
    assert file_name(20) == "replication-20-sessions.csv"
