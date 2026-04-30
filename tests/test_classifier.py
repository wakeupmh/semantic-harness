from __future__ import annotations

from semantic_harness.proxy.classifier import classify_query


def test_classify_doc_lookup_what_is():
    assert classify_query("what is TypeScript strict mode?") == "doc_lookup"


def test_classify_doc_lookup_how_does():
    assert classify_query("how does useEffect work in React?") == "doc_lookup"


def test_classify_doc_lookup_explain():
    assert classify_query("explain the difference between var and let") == "doc_lookup"


def test_classify_doc_lookup_best_practice():
    assert classify_query("what is the best practice for error handling?") == "doc_lookup"


def test_classify_doc_lookup_meaning():
    assert classify_query("what is the meaning of SOLID?") == "doc_lookup"


def test_classify_doc_lookup_examples_of():
    assert classify_query("show me examples of decorator pattern") == "doc_lookup"


def test_classify_code_edit_refactor():
    assert classify_query("refactor the UserService class") == "code_edit"


def test_classify_code_edit_fix_bug():
    assert classify_query("fix the bug in the payment flow") == "code_edit"


def test_classify_code_edit_add_function():
    assert classify_query("add a function to validate email addresses") == "code_edit"


def test_classify_code_edit_create_component():
    assert classify_query("create a new React component for the dashboard") == "code_edit"


def test_classify_code_edit_implement_feature():
    assert classify_query("implement dark mode toggle") == "code_edit"


def test_classify_code_edit_optimize():
    assert classify_query("optimize the SQL query in the report") == "code_edit"


def test_classify_code_edit_deploy():
    assert classify_query("deploy the config change") == "code_edit"


def test_classify_tool_plan_run_command():
    assert classify_query("run the linter and format the files") == "tool_plan"


def test_classify_tool_plan_list_files():
    assert classify_query("list all test files and show their size") == "tool_plan"


def test_classify_tool_plan_open_file():
    assert classify_query("edit the config file") == "tool_plan"


def test_classify_ambiguous_short():
    assert classify_query("help") == "generic"


def test_classify_ambiguous_vs():
    assert classify_query("python vs javascript") == "doc_lookup"


def test_classify_mixed_overlap():
    assert classify_query("explain how to refactor the server and deploy it") == "doc_lookup"


def test_classify_blank():
    assert classify_query("") == "generic"


def test_classify_short():
    assert classify_query("ok") == "generic"
