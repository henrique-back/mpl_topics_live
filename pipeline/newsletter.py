"""The weekly newsletter: an AI-written digest of the papers added by the latest fetch_scopus.py run.

The papers of the latest date of get_data/added.csv are grouped by broad (coarse) topic. A topic with at least
config.NEWSLETTER_MIN_SECTION of them gets its own section; the others, and the papers outside every topic, share an
"Also this week" paragraph. Claude (ai.py) reads their titles and abstracts and writes the sections, linking to a few
of the papers by DOI, and an overview of the recent literature as a whole, with no links: papers per topic, places
named in the abstracts (ner.py) and journals, per month over the updates of the last WINDOW_DAYS, next to this week's
counts and each topic's share of all papers. Links to DOIs that are not among the week's papers are removed.

Writes site/data/newsletter/<date>.json (one issue per fetch date; an existing issue is not rewritten, unless
`--redo`) and rebuilds site/data/newsletter/index.json, the list of issues, newest first.
"""
import argparse
import datetime
import json
import re

import pandas as pd

import ai
import config
import taxonomy

OTHER = 'other'
TARGET_WORDS = 1000  # length of an issue (800-1200 words)
WINDOW_DAYS = 84  # the overview's numbers cover the updates of the last 12 weeks
TOP = 25  # places and journals listed in the overview's numbers

SYSTEM = """You write the weekly newsletter of a living review of the scientific literature on microplastics and \
marine plastic pollution. Each week it summarizes the papers newly indexed in Scopus, for a wide audience: the \
public, journalists and policymakers. Write clear, plain English: explain technical terms briefly or avoid them, no \
abbreviations without spelling them out, no hype, and never overstate: report what the studies found, with their \
scope (place, organism, laboratory or field), and say when results are preliminary or conflicting.

Base every statement only on the material given. The overview describes the recent literature as a whole, from \
"The last 12 weeks in numbers": which broad topics had the most papers, in which countries or regions the studies \
were done and which journals published them, how this week fits in, what changes from month to month, and which \
topics are more or less frequent than in the literature as a whole. It does not report the findings of single \
studies and has no links. Small numbers are noise: a week has about 50 papers and the first and last months may be \
partial, so call something a trend only when it holds over several hundred papers, and say plainly when the record is \
still too short to tell. Say that only some papers name a place.

In the topic sections and the 'also' paragraph, synthesize: say what the week's papers show together (common \
findings, contrasts, new directions) instead of summarizing papers one by one. Cite only a few papers: link at most 2 \
papers per section and at most 8 in the whole issue, choosing the most notable findings. Link with Markdown, using the paper's DOI exactly as given: [short description](https://doi.org/DOI).
Use Markdown only for links and occasional *emphasis*; no headings or lists inside the texts."""

SCHEMA = {'type': 'object', 'additionalProperties': False, 'required': ['title', 'overview', 'sections', 'also'],
          'properties': {
              'title': {'type': 'string', 'description': 'headline of the issue, at most 12 words'},
              'overview': {'type': 'string', 'description': 'the recent literature as a whole (topics, places, journals, trends), no single findings or links, 150-250 words'},
              'sections': {'type': 'array', 'items': {
                  'type': 'object', 'additionalProperties': False, 'required': ['topic', 'heading', 'text'],
                  'properties': {'topic': {'type': 'integer'},
                                 'heading': {'type': 'string', 'description': 'at most 10 words'},
                                 'text': {'type': 'string', 'description': 'one paragraph'}}}},
              'also': {'type': 'string', 'description': 'one paragraph on the other papers ("" if there are none)'}}}

LINK = re.compile(r'\[([^\]]+)\]\(https?://(?:dx\.)?doi\.org/([^)\s]+)\)')


def week_papers():
    """The date of the latest fetch and its papers (paper_id), or (None, []) without a record."""
    if not config.ADDED.exists():
        return None, []
    added = pd.read_csv(config.ADDED)
    if not len(added):
        return None, []
    date = added['added_on'].max()
    return date, added.loc[added['added_on'] == date, 'paper_id'].tolist()


def keep_known_links(text, dois):
    """`text` with the links to DOIs outside `dois` replaced by their link text."""
    return LINK.sub(lambda m: m.group(0) if m.group(2).lower() in dois else m.group(1), text)


def paper_block(row):
    return (f"- DOI: {row.DOI}\n  Title: {row.Title} ({row.Year}, {row.journal})\n"
            f"  Abstract: {row.Abstract}")


def counts(papers, column, date, top=None):
    """Papers per value of `column` (lists are exploded) and month of update, with this week's, most frequent first."""
    rows = papers.explode(column).dropna(subset=[column])
    table = pd.crosstab(rows[column], rows['month'])
    table = table.loc[table.sum(axis=1).sort_values(ascending=False, kind='stable').index]
    table['this week'] = rows.loc[rows['added_on'] == date, column].value_counts().reindex(table.index, fill_value=0)
    return table.head(top) if top else table


def window_numbers(window, date, labels, share_all):
    """The overview's material: the papers of the last WINDOW_DAYS by month of update, with this week's."""
    months = window.groupby('month').agg(updates=('added_on', 'nunique'), papers=('paper_id', 'size'))
    names = {-1: 'outside every topic'} | labels['label'].to_dict()
    topics = counts(window, 'topic', date)
    topics['% in last 12 weeks'] = (100 * topics.drop(columns='this week').sum(axis=1) / len(window)).round(1)
    topics['% of all papers'] = (100 * share_all.reindex(topics.index, fill_value=0)).round(1)
    topics.index = [names.get(t, f'topic {t}') for t in topics.index]
    loc = pd.read_csv(config.NER_DIR / 'data_loc.csv', dtype=str, keep_default_na=False, na_values=[''])
    loc = loc.set_index('paper_id').reindex(window['paper_id'])
    window = window.assign(place=[list(dict.fromkeys(row.dropna())) or None for _, row in loc.iterrows()])
    return (f"## The last 12 weeks in numbers\n{len(window)} papers in {window['added_on'].nunique()} weekly updates "
            f"(this week: {(window['added_on'] == date).sum()}). Per month of update:\n{months.to_string()}\n\n"
            f"Papers per broad topic:\n{topics.to_string()}\n\n"
            f"Places named in the abstracts, extracted automatically; papers naming each place ({window['place'].notna().sum()} "
            f"of {len(window)} papers name one; the {TOP} most frequent):\n{counts(window, 'place', date, TOP).to_string()}\n\n"
            f"Journals ({window['journal'].nunique()} in all; papers in the {TOP} most frequent):\n"
            f"{counts(window, 'journal', date, TOP).to_string()}")


def write_index():
    issues = []
    for path in sorted(config.NEWSLETTER_DIR.glob('*.json')):
        if path.name == 'index.json':
            continue
        issue = json.loads(path.read_text())
        issues.append({'date': issue['date'], 'title': issue['title'], 'n_papers': issue['n_papers']})
    issues.sort(key=lambda issue: issue['date'], reverse=True)
    (config.NEWSLETTER_DIR / 'index.json').write_text(json.dumps(issues, indent=1, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--redo', action='store_true', help="rewrite the latest issue if it exists")
    args = parser.parse_args()

    date, ids = week_papers()
    path = config.NEWSLETTER_DIR / f"{date}.json"
    if not ids:
        print("No papers recorded in added.csv: no issue")
        return
    if path.exists() and not args.redo:
        print(f"The issue of {date} exists")
        return

    major = taxonomy.major(taxonomy.current_version())
    assignments = taxonomy.load_assignments(major)
    coarse = pd.Series(taxonomy.level_topics(assignments['topic'].to_numpy(), 'coarse', major),
                       index=assignments['paper_id'])
    added = pd.read_csv(config.ADDED)
    start = str(datetime.date.fromisoformat(date) - datetime.timedelta(days=WINDOW_DAYS))
    added = added[added['added_on'] > start]
    window = pd.read_csv(config.ALLDATA).rename(columns={'Source title': 'journal'})
    window['paper_id'] = config.paper_ids(window)
    window = window.merge(added, on='paper_id')
    window['month'] = window['added_on'].str[:7]
    window['topic'] = window['paper_id'].map(coarse)
    if window['topic'].isna().any():
        raise SystemExit(f"{window['topic'].isna().sum()} of the recent papers have no topic; run assign.py")
    window['topic'] = window['topic'].astype(int)
    data = window[window['added_on'] == date].reset_index(drop=True)
    labels = taxonomy.load_labels(major).query("level == 'coarse'").set_index('topic')
    sizes = data['topic'].value_counts()
    own = [t for t in sizes.index if t != -1 and sizes[t] >= config.NEWSLETTER_MIN_SECTION]
    data['section'] = data['topic'].where(data['topic'].isin(own), OTHER)

    blocks = [window_numbers(window, date, labels, coarse.value_counts(normalize=True))]
    for section, papers in data.groupby('section', sort=False):
        if section == OTHER:
            continue
        label = labels['label'].get(section, f"topic {section}")
        description = labels['description'].get(section, '')
        blocks.append(f"## Section topic={section}: {label} ({len(papers)} papers)\n{description}\n"
                      + '\n'.join(paper_block(row) for row in papers.itertuples()))
    others = data[data['section'] == OTHER]
    if len(others):
        blocks.append(f"## Also this week ({len(others)} papers from other topics)\n"
                      + '\n'.join(paper_block(row) for row in others.itertuples()))
    # Word budget: about TARGET_WORDS in all, shared by the sections after the overview and 'also' paragraphs
    per_section = max(60, (TARGET_WORDS - 150 - (100 if len(others) else 0)) // max(len(own), 1))
    prompt = (f"This week {len(data)} papers were added. Write the issue: a title, an overview, one section per "
              f"topic below (in the order given, with its topic number), and the 'also' paragraph"
              f"{'' if len(others) else ' (empty: there are no other papers)'}.\n"
              f"Length: the overview 150-250 words, each section about {per_section} words"
              f"{', the also paragraph about 100 words' if len(others) else ''}. The whole issue must stay between "
              f"800 and 1200 words: select the most important findings rather than covering every paper.\n\n"
              + '\n\n'.join(blocks))
    print(f"Writing the issue of {date}: {len(data)} papers, {len(own)} sections, with {config.CLAUDE_MODEL}...")
    issue = ai.ask(prompt, SCHEMA, SYSTEM)

    dois = set(data['DOI'].dropna().str.strip().str.lower())
    sections = []
    for section in issue['sections']:
        if section['topic'] not in own:
            continue
        sections.append({'topic': section['topic'], 'label': labels['label'].get(section['topic'], ''),
                         'heading': section['heading'], 'text': keep_known_links(section['text'], dois),
                         'n_papers': int(sizes[section['topic']])})
    overview = LINK.sub(lambda m: m.group(1), issue['overview'])  # the overview has no links
    also = keep_known_links(issue['also'], dois)
    texts = [also] + [s['text'] for s in sections]
    cited = sorted({m.group(2).lower() for text in texts for m in LINK.finditer(text)})
    titles = dict(zip(data['DOI'].str.strip().str.lower(), data['Title']))
    result = {'date': date, 'title': issue['title'].strip(), 'n_papers': len(data),
              'overview': overview, 'sections': sections, 'also': also, 'n_also': len(others),
              'cited': [{'doi': d, 'title': titles.get(d, '')} for d in cited],
              'model': config.CLAUDE_MODEL, 'taxonomy': taxonomy.current_version()}
    config.NEWSLETTER_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    write_index()
    words = sum(len(text.split()) for text in [result['overview'], result['also']] + [s['text'] for s in sections])
    print(f"Saved {path.relative_to(config.ROOT)}: '{result['title']}', {words} words, {len(cited)} papers linked")


if __name__ == '__main__':
    main()
