"""Verify restored assets and exercise CampusAssist with fictional inputs."""

import argparse
import json

import yaml

from .data_preparation import ROOT, json_bytes
from .faq_knowledge_base import official_url, write_output

REPORTS = ROOT / "data" / "private" / "integration"
ARTIFACT_CHECKS = REPORTS / "artifact_checks.json"
APP_SMOKE = REPORTS / "app_smoke.json"
VERIFIED_ARTIFACTS = {"intent": "verified", "faq": "verified", "distress": "verified"}


def _verify_intent() -> None:
    from .evaluate_intent import FREEZE_FILE, verify_experiment

    verified = verify_experiment().freeze
    if json.loads((ROOT / FREEZE_FILE).read_bytes()) != verified:
        raise ValueError("The restored intent freeze does not match the approved experiment")


def verify_artifacts() -> None:
    """Use the component checks without running training or held-out evaluation."""
    from .distress_inference import load_runtime
    from .faq_retrieval import FAQRetriever

    for name, check in (("intent", _verify_intent), ("faq", FAQRetriever.load), ("distress", load_runtime)):
        try:
            check()
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
            raise ValueError(f"Restored {name} validation failed ({type(error).__name__})") from None
        print(f"Restored {name} artifacts verified.")
    write_output(ARTIFACT_CHECKS, json_bytes(VERIFIED_ARTIFACTS))


def smoke_app() -> None:
    """Exercise the actual app and record only outcomes of the probes."""
    import torch
    from streamlit.testing.v1 import AppTest

    from .chatbot import GUIDED_FAQ_QUESTIONS, available_guided_faqs, compose_response
    from .distress_support import RESOURCES

    if json.loads(ARTIFACT_CHECKS.read_bytes()) != VERIFIED_ARTIFACTS:
        raise ValueError("Run the restored-artifact verification stage before the app smoke check")
    settings = yaml.safe_load((ROOT / "params.yaml").read_bytes())["integration"]
    topics = settings["guided_topics"]
    cpu_threads = settings["cpu_threads"]
    if (
        not isinstance(topics, list)
        or not topics
        or any(not isinstance(topic, str) or topic not in GUIDED_FAQ_QUESTIONS for topic in topics)
        or len(set(topics)) != len(topics)
    ):
        raise ValueError("integration.guided_topics must contain distinct guided topic keys")
    if type(cpu_threads) is not int or cpu_threads < 1:
        raise ValueError("integration.cpu_threads must be a positive integer")
    torch.set_num_threads(cpu_threads)

    emergency = compose_response(emergency_requested=True)
    app = AppTest.from_file(ROOT / "app.py", default_timeout=30).run()
    emergency_control = any("<summary>Emergency help</summary>" in item.proto.body for item in app.get("html"))
    if app.exception or emergency["route"] != "emergency" or not emergency_control:
        raise ValueError("The independent emergency check failed")

    guided = {}
    options = available_guided_faqs()
    if not {f"guided_{topic}" for topic in topics} <= {option.button_key for option in options}:
        raise ValueError("A configured guided topic has no available FAQ")
    links = []
    for index, option in enumerate(options, start=1):
        app.button(key=option.button_key).click().run()
        links = [item.proto.url for item in app.get("link_button") if item.proto.label == "Read the official source"]
        if app.exception or len(links) != index or not official_url(links[-1]):
            raise ValueError(f"Guided FAQ did not return an official source for {option.faq_id}")
        guided[option.faq_id] = "official_source"

    typed_question = "how to check timetable"
    typed_response = compose_response(typed_question)
    app.chat_input[0].set_value(typed_question).run()
    typed_sources = [
        item.proto.url for item in app.get("link_button") if item.proto.label == "Read the official source"
    ]
    if (
        app.exception or typed_response.get("faq_id") != "faq-024"
        or typed_sources != [*links, typed_response["source_url"]]
        or app.chat_message[-1].text[0].value != typed_response["message"]
    ):
        raise ValueError("The typed timetable question did not render its reviewed answer and source")

    app.chat_input[0].set_value("Where can I download my tuition receipt?").run()
    if app.exception or len(app.chat_message) != 2 * (len(options) + 2):
        raise ValueError("The free-text input did not produce a new response")
    sources_after_free_text = [
        item.proto.url for item in app.get("link_button") if item.proto.label == "Read the official source"
    ]
    if sources_after_free_text != typed_sources:
        raise ValueError("The free-text request produced an unexpected FAQ source")
    app.chat_input[0].set_value("I need someone to listen.").run()
    support_links = [item.proto.url for item in app.get("link_button")]
    expected_support = [RESOURCES[key].url for key in ("counselling", "advisor")]
    if app.exception or support_links[-2:] != expected_support:
        raise ValueError("The fictional support request did not show both approved support links")
    support_route = "advisor"
    app.button(key="clear_campus_chat").click().run()
    if app.exception or app.chat_message or app.get("link_button"):
        raise ValueError("Clearing the chat did not remove its messages and links")

    write_output(APP_SMOKE, json_bytes({
        "emergency_route": emergency["route"],
        "guided_faqs": guided,
        "typed_faq": typed_response["faq_id"],
        "unsupported_free_text": "no_faq_source",
        "support_route": support_route,
        "clear_chat": "passed",
    }))
    print(f"Passed {len(options)} guided FAQ checks, typed FAQ and abstention, support, emergency, and clear chat.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "smoke"))
    args = parser.parse_args()
    try:
        if args.command == "verify":
            verify_artifacts()
        else:
            smoke_app()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(1, f"CampusAssist integration check failed: {error}\n")


if __name__ == "__main__":
    main()
