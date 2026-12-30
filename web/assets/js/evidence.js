// Local, inspectable heuristics. Keep the original sentence for review.
import { fold, requiredYears, yearsExperience } from "./nlp.js";
const clauses = (text) =>
  text
    .split(
      /(?:\n|;|(?<=[.!?])\s+|,?\s+(?:but|however|although)\s+|,\s*(?=\d+\+? years?))/i,
    )
    .map((s) => s.trim())
    .filter(Boolean);
const levels = [
  "Missing",
  "Negated",
  "Planned",
  "Learning",
  "Beginner",
  "Mentioned",
  "Demonstrated",
];
export function status(s) {
  if (
    /\b(never|without|no|not(?! only)|cannot|can't|haven't|don't|didn't|lack(?:ing)?|unfamiliar)\b/i.test(
      fold(s),
    )
  )
    return "Negated";
  if (/\b(plan(?:ning)?|want|intend|hope|aspire|interested)\b/i.test(s))
    return "Planned";
  if (
    /\b((?<!machine )(?<!deep )(?<!reinforcement )learning|studying|taking a course)\b/i.test(
      s,
    )
  )
    return "Learning";
  if (/\b(basic|beginner|introductory|novice)\b/i.test(s)) return "Beginner";
  return /\b(built|used|automated|implemented|led|developed|deployed|trained|reduced|improved|analy[sz]ed|designed|created|maintained|managed|wrote|tested|migrated|delivered)\b/i.test(
    s,
  )
    ? "Demonstrated"
    : "Mentioned";
}
export function profile(text, matcher) {
  const entries = new Map(),
    clean = [];
  for (const line of clauses(text)) {
    const label = status(line),
      hits = matcher.find(line);
    if (!hits.length || levels.indexOf(label) >= 4) clean.push(line);
    for (const { skill } of hits) {
      const prev = entries.get(skill);
      if (!prev || levels.indexOf(prev.label) < levels.indexOf(label))
        entries.set(skill, { label, line });
    }
  }
  return { entries, text: clean.join("\n"), years: yearsExperience(text) };
}
export function requirements(text, matcher) {
  const map = new Map();
  let section = "Listed";
  for (const line of clauses(text)) {
    const optional =
      /\b(preferred|optional|bonus|nice.to.have|a plus|desirable)\b/i.test(
        line,
      );
    const mandatory =
      /\b(require(?:d|ments?|s)?|must|minimum|essential)\b/i.test(line);
    const priority = optional ? "Preferred" : mandatory ? "Required" : section;
    const hits = matcher.find(line);
    if (!hits.length && line.length < 50)
      section = /responsibilities|about|benefits/i.test(line)
        ? "Listed"
        : priority;
    for (const { skill } of hits) {
      const years = requiredYears(
        line.replace(/preferred|optional|nice.to.have/gi, ""),
      );
      const prev = map.get(skill);
      if (
        !prev ||
        priority === "Required" ||
        (prev.priority === "Preferred" && priority === "Listed")
      )
        map.set(skill, {
          skill,
          priority,
          years: Math.max(years, prev?.priority === priority ? prev.years : 0),
          quote: line,
        });
    }
  }
  return [...map.values()].sort(
    (a, b) =>
      ["Required", "Listed", "Preferred"].indexOf(a.priority) -
      ["Required", "Listed", "Preferred"].indexOf(b.priority),
  );
}
export function compare(person, needs) {
  const rows = needs.map((x) => ({
    ...x,
    ...(person.entries.get(x.skill) || { label: "Missing", line: "" }),
  }));
  const matched = rows.filter((r) => levels.indexOf(r.label) >= 4);
  const shown = matched.filter((r) => r.label === "Demonstrated").length;
  const weight = (r) =>
    r.priority === "Required" ? 2 : r.priority === "Preferred" ? 0.5 : 1;
  const value = { Beginner: 0.25, Mentioned: 0.5, Demonstrated: 1 };
  const coverage = rows.length
    ? Math.round(
        (100 * matched.reduce((v, r) => v + weight(r) * value[r.label], 0)) /
          rows.reduce((v, r) => v + weight(r), 0),
      )
    : null;
  const sufficient = matched.length >= 3 && shown > 0;
  return { rows, coverage, shown, sufficient, matched: matched.length };
}
