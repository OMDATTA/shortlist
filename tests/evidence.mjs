import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import {
  SkillMatcher,
  yearsExperience,
  requiredYears,
} from "../web/assets/js/nlp.js";
import {
  profile,
  requirements,
  compare,
  status,
} from "../web/assets/js/evidence.js";
import { chunkWords } from "../web/assets/js/match.js";
const matcher = new SkillMatcher(
  JSON.parse(
    readFileSync(new URL("../web/assets/data/core.json", import.meta.url)),
  ).skills,
);
const job =
  "Data Analyst\nRequired skills include Python, SQL, Tableau and Excel.";
const assess = (text) =>
  compare(profile(text, matcher), requirements(job, matcher));
const denied = assess("I have never used Python, SQL, Tableau or Excel.");
assert.equal(denied.matched, 0);
assert.equal(denied.sufficient, false);
assert.equal(denied.rows.filter((r) => r.label === "Negated").length, 4);
assert.equal(
  assess("I built dashboards using Python, SQL, Tableau and Excel.").shown,
  4,
);
assert.equal(assess("I used Python but never SQL.").matched, 1);
assert.equal(status("I built machine learning pipelines."), "Demonstrated");
assert.equal(status("Currently learning Python"), "Learning");
assert.equal(status("Planning to learn SQL"), "Planned");
assert.equal(status("Basic Python"), "Beginner");
assert.equal(
  yearsExperience("Education\nB.Tech 2020 – 2024\nM.Tech 2024 – 2026"),
  0,
);
assert.equal(
  yearsExperience(
    "Intern, June 2024 - August 2024\nEducation: January 2020 - May 2024",
  ),
  0,
);
assert.equal(yearsExperience("Work experience\n2019 - 2022\n2021 - 2024"), 5);
const req = "We require 5 years in Python, 2 years of SQL preferred.";
assert.equal(requiredYears(req), 5);
assert.equal(
  requiredYears("Founded 10 years ago, we welcome new graduates."),
  0,
);
assert.deepEqual(
  requirements(req, matcher).map((r) => [r.skill, r.priority, r.years]),
  [
    ["Python", "Required", 5],
    ["SQL", "Preferred", 2],
  ],
);
assert.equal(
  assess("Alex Smith\nBuilt Python dashboards").coverage,
  assess("Priya Raman\nBuilt Python dashboards").coverage,
);
assert.ok(
  chunkWords("data ".repeat(2500) + "tail")
    .at(-1)
    .endsWith("tail"),
);
console.log("Evidence regression tests passed.");
