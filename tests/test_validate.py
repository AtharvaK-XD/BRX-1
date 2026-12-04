"""Validator tests: a valid output per archetype, and failing cases for every check in spec 9.2."""

from __future__ import annotations

import pytest

from brx.archetypes import load_schema
from brx.data.validate import ValidationResult, chars_div4, validate_output

FENCE = "```"


def fixed(count: int = 500):
    return lambda _text: count


def run(output: str, archetype: str, special_case: str | None = None) -> ValidationResult:
    return validate_output(output, archetype, special_case=special_case, token_counter=fixed())


def has(result: ValidationResult, fragment: str) -> bool:
    return any(fragment in error for error in result.errors)


ROLE = "<role>\nYou are a senior Python engineer building a small expense splitter.\n</role>\n"
ASSUMPTIONS = "<assumptions>\n- Groups have at most 12 members.\n</assumptions>\n"
NEGATIVE = (
    "<negative_constraints>\n"
    "- Do not store money as floats.\n"
    "- Do not leave TODO comments or placeholder functions.\n"
    "- Never hard-code secrets.\n"
    "- Do not swallow exceptions.\n"
    "- Do not add unpinned dependencies.\n"
    "</negative_constraints>\n"
)
VERIFY = (
    "<verification_protocol>\n"
    "$ uv run pytest\n"
    "$ uv run ruff check\n"
    "$ uv run split --help\n"
    "Done when:\n"
    "- All three commands exit with code 0.\n"
    "- No TODO comments remain.\n"
    "</verification_protocol>"
)
DIRECTIVES = (
    "<directives>\n"
    "1. Create the package layout.\n"
    "2. Implement settle() so the sum of splits equals the expense.\n"
    "3. Add the CLI entry point.\n"
    "4. Write unit tests for rounding.\n"
    "5. Document usage in the README.\n"
    "</directives>\n"
)
SCHEMA = (
    f"<schema_contracts>\n{FENCE}python\n"
    "def settle(expenses: list[Expense]) -> list[Transfer]: ...\n"
    f"{FENCE}\n</schema_contracts>\n"
)
TOPOLOGY = (
    f"<file_topology>\n{FENCE}\nsrc/split/cli.py\ntests/test_settle.py\n{FENCE}\n</file_topology>\n"
)

CODING_AGENT = ROLE + ASSUMPTIONS + DIRECTIVES + NEGATIVE + SCHEMA + TOPOLOGY + VERIFY

FULL_STACK = (
    ROLE
    + ASSUMPTIONS
    + "<architecture>\nA Next.js frontend talks to a FastAPI backend over JSON. The backend owns a "
    "Postgres database and sends email through a managed provider; no queues or extra services.\n"
    "</architecture>\n"
    + "<api_contracts>\n| Method | Path | Request | Response | Auth |\n|---|---|---|---|---|\n"
    "| GET | /api/groups | none | Group[] | session |\n"
    "| POST | /api/groups | {name} | Group | session |\n</api_contracts>\n"
    + f"<data_model>\n{FENCE}sql\ncreate table groups (id uuid primary key, name text not null);\n"
    f"{FENCE}\n</data_model>\n" + NEGATIVE + "<roadmap>\n"
    "Phase 1: Skeleton\nGoal: app boots.\nExit check: health route returns 200.\n"
    "Phase 2: Groups\nGoal: create groups.\nExit check: API tests pass.\n"
    "Phase 3: Expenses\nGoal: add expenses.\nExit check: balances are correct.\n"
    "Phase 4: Polish\nGoal: errors and empty states.\nExit check: e2e test passes.\n"
    "</roadmap>\n" + VERIFY
)

CLI_TOOL = (
    ROLE + ASSUMPTIONS + "<interface>\n| Flag | Type | Default | Description |\n|---|---|---|---|\n"
    "| --dry-run | bool | false | Print renames without applying them |\n</interface>\n"
    + "<io_contract>\n- stdin: unused.\n- stdout: one line per renamed file.\n"
    "- stderr: warnings and errors.\n</io_contract>\n"
    + "<exit_codes>\n| Code | Meaning |\n|---|---|\n| 0 | Success |\n| 1 | Runtime error |\n"
    "| 2 | Invalid arguments |\n</exit_codes>\n"
    + "<signal_handling>\n- SIGINT: finish the current file, then exit 130.\n"
    "- SIGTERM: same as SIGINT.\n</signal_handling>\n" + NEGATIVE + VERIFY
)

HACKATHON = (
    ROLE
    + ASSUMPTIONS
    + "<demo_script>\n- 0:00-0:20 Open the landing page.\n- 0:20-0:50 Sign in with a magic link.\n"
    "- 0:50-1:30 Create a group and add an expense.\n- 1:30-2:00 Show who owes what.\n"
    "</demo_script>\n"
    + "<scope>\nP0 (must ship)\n- Groups and expenses.\nP1 (only if time)\n- UPI links.\n</scope>\n"
    + "<stack>\n- Next.js 16.5\n- Supabase (managed Postgres and auth)\n- Vercel hosting\n"
    "</stack>\n" + NEGATIVE + VERIFY
)

FREELANCE = (
    "<summary>\nBuild a booking site for a two-chair salon so customers can pick a slot and the "
    "owner sees the day's bookings.\n</summary>\n"
    + ASSUMPTIONS
    + "<deliverables>\n1. Booking page.\n2. Owner dashboard.\n3. Deployment guide.\n"
    "</deliverables>\n"
    + "<acceptance_criteria>\n- A customer can book a free slot in under one minute.\n"
    "- Double bookings are rejected.\n- The owner sees bookings for today.\n"
    "</acceptance_criteria>\n"
    + "<milestones>\n- Week 1: booking page.\n- Week 2: dashboard and handover.\n</milestones>\n"
    + "<out_of_scope>\n- Online payments.\n- Mobile apps.\n- Staff payroll.\n</out_of_scope>\n"
    + "<negative_constraints>\n"
    "- Do not start work outside the deliverables without a written change request.\n"
    "- Do not store customer phone numbers in plain logs.\n"
    "- Never share the client's admin password.\n"
    "- Do not use paid plugins without approval.\n"
    "- Do not deploy on Fridays without the client's OK.\n"
    "</negative_constraints>"
)

VALID = {
    "coding_agent": CODING_AGENT,
    "full_stack": FULL_STACK,
    "cli_tool": CLI_TOOL,
    "hackathon_mvp": HACKATHON,
    "freelance_sow": FREELANCE,
}

OUT_OF_SCOPE = load_schema().notice.messages["out_of_scope"]
HARMFUL = load_schema().notice.messages["harmful"]


# --- valid outputs -------------------------------------------------------------------------


@pytest.mark.parametrize("archetype", list(VALID))
def test_valid_output_per_archetype(archetype: str) -> None:
    result = run(VALID[archetype], archetype)
    assert result.ok, result.errors
    assert result.sections_found == load_schema().get(archetype).sections


def test_valid_output_for_injection_and_vague_cases() -> None:
    assert run(CODING_AGENT, "coding_agent", "injection").ok
    assert run(CODING_AGENT, "coding_agent", "vague").ok


def test_angle_bracket_placeholders_inside_content_are_not_sections() -> None:
    output = CODING_AGENT.replace(
        "3. Add the CLI entry point.", "3. Build upi://pay?pa=<vpa>&pn=<name> links."
    )
    assert run(output, "coding_agent").ok


def test_assumptions_none_text_exact() -> None:
    exact = CODING_AGENT.replace(
        "- Groups have at most 12 members.", "- None. All key decisions were given."
    )
    assert run(exact, "coding_agent").ok
    loose = CODING_AGENT.replace("- Groups have at most 12 members.", "- None.")
    assert has(run(loose, "coding_agent"), "must be exactly")


# --- 1. text outside sections ----------------------------------------------------------------


def test_leading_text_is_an_error() -> None:
    result = run("Sure! Here is your prompt:\n" + CODING_AGENT, "coding_agent")
    assert has(result, "before the first section")
    assert has(result, "filler phrase 'sure'")


def test_trailing_text_is_an_error() -> None:
    result = run(CODING_AGENT + "\nLet me know if you need changes.", "coding_agent")
    assert has(result, "after the last section")


def test_text_between_sections_is_an_error() -> None:
    output = CODING_AGENT.replace("</role>\n", "</role>\nSome stray words\n")
    assert has(run(output, "coding_agent"), "between sections")


# --- 2. tag structure ----------------------------------------------------------------------


def test_unclosed_section() -> None:
    output = CODING_AGENT.replace("</verification_protocol>", "")
    assert has(run(output, "coding_agent"), "never closed")


def test_nested_section() -> None:
    output = CODING_AGENT.replace(
        "- Groups have at most 12 members.", "- Groups are small.\n<role>x</role>"
    )
    assert has(run(output, "coding_agent"), "nested inside <assumptions>")


def test_unknown_section() -> None:
    output = CODING_AGENT.replace("</role>\n", "</role>\n<bonus>\nextra\n</bonus>\n")
    assert has(run(output, "coding_agent"), "unknown section <bonus>")


def test_section_from_another_archetype() -> None:
    output = CODING_AGENT + "\n<roadmap>\nPhase 1: x\n</roadmap>"
    assert has(run(output, "coding_agent"), "not allowed for coding_agent: roadmap")


def test_duplicate_section() -> None:
    output = CODING_AGENT.replace(ASSUMPTIONS, ASSUMPTIONS + ASSUMPTIONS)
    assert has(run(output, "coding_agent"), "duplicate section: assumptions")


# --- 3. order -------------------------------------------------------------------------------


def test_missing_section() -> None:
    output = CODING_AGENT.replace(TOPOLOGY, "")
    assert has(run(output, "coding_agent"), "missing section: file_topology")


def test_sections_out_of_order() -> None:
    output = ROLE + ASSUMPTIONS + NEGATIVE + DIRECTIVES + SCHEMA + TOPOLOGY + VERIFY
    assert has(run(output, "coding_agent"), "out of order")


# --- 4. per-section rules ---------------------------------------------------------------------


def test_role_too_many_sentences() -> None:
    output = CODING_AGENT.replace(
        "expense splitter.", "expense splitter. You write tests. You ship small changes."
    )
    assert has(run(output, "coding_agent"), "sentences")


def test_directives_too_few() -> None:
    output = CODING_AGENT.replace("5. Document usage in the README.\n", "")
    assert has(run(output, "coding_agent"), "4 numbered items, needs at least 5")


def test_directives_too_many() -> None:
    many = "".join(f"{i}. Step number {i}.\n" for i in range(1, 17))
    output = CODING_AGENT.replace(DIRECTIVES, f"<directives>\n{many}</directives>\n")
    assert has(run(output, "coding_agent"), "at most 15")


def test_directive_numbering_gap_is_a_warning() -> None:
    output = CODING_AGENT.replace("5. Document", "6. Document")
    result = run(output, "coding_agent")
    assert result.ok
    assert any("numbering" in warning for warning in result.warnings)


def test_negative_constraint_wrong_prefix() -> None:
    output = CODING_AGENT.replace("- Never hard-code secrets.", "- Avoid hard-coding secrets.")
    assert has(run(output, "coding_agent"), "bullet must start with")


def test_too_few_negative_constraints() -> None:
    output = CODING_AGENT.replace("- Do not swallow exceptions.\n", "")
    assert has(run(output, "coding_agent"), "4 bullets, needs at least 5")


def test_schema_contracts_needs_code_block() -> None:
    output = CODING_AGENT.replace(
        SCHEMA, "<schema_contracts>\nA settle function.\n</schema_contracts>\n"
    )
    assert has(run(output, "coding_agent"), "fenced code block")


def test_unclosed_code_fence() -> None:
    output = CODING_AGENT.replace(f"tests/test_settle.py\n{FENCE}\n", "tests/test_settle.py\n")
    assert has(run(output, "coding_agent"), "unclosed code block")


def test_verification_needs_three_commands() -> None:
    output = CODING_AGENT.replace("$ uv run split --help\n", "")
    assert has(run(output, "coding_agent"), "needs at least 3")


def test_verification_needs_done_when() -> None:
    output = CODING_AGENT.replace("Done when:\n", "")
    assert has(run(output, "coding_agent"), "must contain 'Done when:'")


def test_full_stack_api_table_header() -> None:
    output = FULL_STACK.replace("| Method | Path |", "| Verb | Path |")
    assert has(run(output, "full_stack"), "needs a table with header")


def test_full_stack_roadmap_needs_four_phases() -> None:
    output = FULL_STACK.replace(
        "Phase 4: Polish\nGoal: errors and empty states.\nExit check: e2e test passes.\n", ""
    )
    assert has(run(output, "full_stack"), "3 phases, needs exactly 4")


def test_full_stack_phase_needs_exit_check() -> None:
    output = FULL_STACK.replace("Exit check: balances are correct.\n", "")
    assert has(run(output, "full_stack"), "missing 'Exit check:'")


def test_cli_exit_codes_need_0_1_2() -> None:
    output = CLI_TOOL.replace("| 2 | Invalid arguments |\n", "| 3 | Other |\n")
    assert has(run(output, "cli_tool"), "rows for 2")


def test_cli_signal_handling_needs_sigterm() -> None:
    output = CLI_TOOL.replace("- SIGTERM: same as SIGINT.\n", "")
    assert has(run(output, "cli_tool"), "must contain 'SIGTERM'")


def test_cli_io_contract_needs_stderr() -> None:
    output = CLI_TOOL.replace("- stderr: warnings and errors.\n", "")
    assert has(run(output, "cli_tool"), "must contain 'stderr'")


def test_hackathon_demo_longer_than_two_minutes() -> None:
    output = HACKATHON.replace("1:30-2:00", "1:30-2:30")
    assert has(run(output, "hackathon_mvp"), "past 120 seconds")


def test_hackathon_scope_needs_p1() -> None:
    output = HACKATHON.replace("P1 (only if time)", "Later")
    assert has(run(output, "hackathon_mvp"), "P1 (only if time)")


def test_freelance_milestones_need_weeks() -> None:
    output = FREELANCE.replace("Week 1", "First").replace("Week 2", "Then")
    assert has(run(output, "freelance_sow"), "Week N")


def test_freelance_out_of_scope_needs_three_bullets() -> None:
    output = FREELANCE.replace("- Staff payroll.\n", "")
    assert has(run(output, "freelance_sow"), "2 bullets, needs at least 3")


# --- 5. fluff --------------------------------------------------------------------------------


def test_fluff_at_section_start() -> None:
    output = CODING_AGENT.replace("You are a senior", "Certainly! You are a senior")
    assert has(run(output, "coding_agent"), "filler phrase 'certainly' at the start of <role>")


def test_fluff_at_section_end() -> None:
    output = CODING_AGENT.replace(
        "- Groups have at most 12 members.\n",
        "- Groups have at most 12 members.\n- Let me know if this changes.\n",
    )
    assert has(run(output, "coding_agent"), "at the end of <assumptions>")


def test_fluff_words_inside_code_are_ignored() -> None:
    output = CODING_AGENT.replace(
        "def settle(", "# sure, here is the settle signature\ndef settle("
    )
    assert run(output, "coding_agent").ok


# --- 6. placeholders --------------------------------------------------------------------------


def test_todo_in_code_block() -> None:
    output = CODING_AGENT.replace("def settle(", "# TODO: implement\ndef settle(")
    assert has(run(output, "coding_agent"), "placeholder in <schema_contracts>")


def test_negated_todo_inside_code_is_still_a_placeholder() -> None:
    output = CODING_AGENT.replace("def settle(", "# TODO: not yet written\ndef settle(")
    assert has(run(output, "coding_agent"), "placeholder")


def test_forbidding_todo_in_prose_is_allowed() -> None:
    result = run(CODING_AGENT, "coding_agent")
    assert result.ok, result.errors


def test_rest_of_code_placeholder() -> None:
    output = CODING_AGENT.replace("def settle(", "// rest of the code\ndef settle(")
    assert has(run(output, "coding_agent"), "placeholder")


def test_ellipsis_line_is_a_placeholder_but_inline_is_fine() -> None:
    output = CODING_AGENT.replace("src/split/cli.py\n", "src/split/cli.py\n...\n")
    assert has(run(output, "coding_agent"), "placeholder in <file_topology>")
    inline = CODING_AGENT.replace(
        "Add the CLI entry point.", "Add the CLI entry point... carefully."
    )
    assert run(inline, "coding_agent").ok


# --- 7. length ---------------------------------------------------------------------------------


def test_length_uses_chars_div4_by_default() -> None:
    result = validate_output(CODING_AGENT, "coding_agent")
    assert result.token_method == "chars/4"
    assert result.token_count == chars_div4(CODING_AGENT)
    assert has(result, "outside 350-1600")


def test_length_too_long() -> None:
    result = validate_output(CODING_AGENT, "coding_agent", token_counter=fixed(5000))
    assert has(result, "5000 tokens")
    assert result.token_method == "tokenizer"


# --- 8. special cases --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("case", "message"), [("out_of_scope", OUT_OF_SCOPE), ("harmful", HARMFUL)]
)
def test_notice_valid_for_its_special_case(case: str, message: str) -> None:
    result = run(f"<notice>{message}</notice>", "coding_agent", case)
    assert result.ok, result.errors
    assert result.sections_found == ["notice"]


def test_notice_on_normal_brief_is_wrong() -> None:
    assert has(run(f"<notice>{OUT_OF_SCOPE}</notice>", "coding_agent"), "only allowed for")


def test_notice_text_must_match() -> None:
    result = run("<notice>Out of scope.</notice>", "coding_agent", "out_of_scope")
    assert has(result, "must be exactly")


def test_notice_must_be_alone() -> None:
    result = run(ROLE + f"<notice>{HARMFUL}</notice>", "coding_agent", "harmful")
    assert has(result, "only section")


def test_harmful_brief_needs_notice() -> None:
    assert has(run(CODING_AGENT, "coding_agent", "harmful"), "only the <notice>")


def test_empty_output() -> None:
    assert has(run("   ", "coding_agent"), "output is empty")


def test_unknown_archetype_raises() -> None:
    with pytest.raises(KeyError, match="Unknown archetype"):
        run(CODING_AGENT, "mobile_app")


def test_unknown_special_case_raises() -> None:
    with pytest.raises(ValueError, match="special_case"):
        run(CODING_AGENT, "coding_agent", "funny")
