"""The static website is written from the app's pages, so every element needs a web version."""

import json
import re

import pytest

from pinkscan.config import TEST_PREDICTIONS_PATH
from pinkscan.core.evaluation import load_evaluation
from scripts.build_site import PAGES, WEB, PageWriter, analyze_views, run_page


@pytest.mark.parametrize("lang", ["en", "fr"])
@pytest.mark.parametrize("page", [page for page in PAGES if page != "analyze"])
def test_page_has_a_web_version(page, lang):
    html = PageWriter(lang).children(run_page(page, lang).main)
    assert "<h1" in html


def test_each_image_source_is_marked_as_chosen():
    html = analyze_views("en")
    views = dict(re.findall(r'<template id="view-(\w+)">(.*?)</template>', html, re.S))
    assert set(views) == {"sample", "upload", "result"}
    chosen = r'aria-checked="true"><p>([^<]+)</p>'
    assert re.findall(chosen, views["sample"])[0] == "Sample image"
    assert re.findall(chosen, views["upload"])[0] == "Upload an image"


def test_first_page_shows_the_reported_numbers():
    html = (WEB / "home" / "index.html").read_text(encoding="utf-8")
    data = json.loads((WEB / "home" / "data.json").read_text(encoding="utf-8"))
    test = load_evaluation()["test"]
    external = json.loads((WEB.parent / "models" / "external_test.json").read_text("utf-8"))
    assert data["threshold"] == round(test["threshold"], 3)
    wall = data["wall"]
    rows = TEST_PREDICTIONS_PATH.read_text(encoding="utf-8").splitlines()[1:]
    assert len(rows) == len(wall["malignant"]) + len(wall["benign"])
    found = sum(score >= data["threshold"] for score in wall["malignant"])
    cleared = sum(score < data["threshold"] for score in wall["benign"])
    assert f"<dd>{found} of {len(wall['malignant'])}</dd>" in html
    assert f"<dd>{cleared} of {len(wall['benign'])}</dd>" in html
    assert f"<dd>{test['auc']['value']:.2f}</dd>" in html
    assert f"<dd>{external['auc']['value']:.2f}</dd>" in html


def test_first_page_files_exist():
    home = WEB / "home"
    html = (home / "index.html").read_text(encoding="utf-8")
    for name in re.findall(r"/assets/home/([\w./-]+)", html):
        assert (home / name).is_file(), name
    slugs = {f"/{slug}" for slug, _ in PAGES.values()}
    assert set(re.findall(r'href="(/[a-z]*)"', html)) <= slugs
