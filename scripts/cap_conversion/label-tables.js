export const meta = {
  name: 'label-tables',
  description: 'Describe each table picture in converted papers, so an AI can find tables by searching text',
  whenToUse: 'After MinerU (-t false), before md_repair.py --table-labels. args: {papers: [paper auto folders], model?, effort?, python?, tool?}',
  phases: [
    { title: 'Describe', detail: 'one agent per paper looks at its table pictures and saves a description of each' },
  ],
}

// args: {papers: ["MinerU/output/<paper>/auto", ...], model?: 'opus' | 'sonnet' | 'haiku',
//        effort?: 'low' | 'medium' | 'high', python?: 'python', tool?: '<path to tools/table_labels.py>'}
//        — a bare array of folders also works. Opus is the default because accuracy matters more than
//        cost here: a Sonnet run of 19 tables used <1% of a Max 5x plan.
// The folders that still need descriptions:  python tools/table_labels.py list MinerU/output --dirs
const fwd = (s) => String(s).trim().replace(/\\/g, '/').replace(/\/+$/, '')
const input = Array.isArray(args) ? { papers: args } : (args || {})
const given = Array.isArray(input.papers) ? input.papers : []
const papers = given.filter((p) => typeof p === 'string' && p.trim()).map(fwd)
const model = input.model || 'opus'
const effort = input.effort || 'medium'
const py = fwd(input.python || 'python')
const tool = fwd(input.tool || 'tools/table_labels.py')

const SUMMARY = {
  type: 'object',
  properties: {
    described: { type: 'integer', description: 'tables whose description was saved' },
    not_tables: { type: 'array', items: { type: 'string' }, description: 'images that turned out not to be tables' },
    problems: { type: 'array', items: { type: 'string' }, description: 'anything that went wrong; empty if nothing did' },
  },
  required: ['described', 'problems'],
}

const prompt = (dir) => `You are describing the tables of ONE research paper that has been converted to Markdown.
In that Markdown every table is only a picture (a crop of the PDF page). Your description of each
table will be the only text about it that an AI searching these papers can see, so it decides
whether that AI finds the right table and opens the picture. Make it precise and complete.

Paper folder: ${dir}

1. With the Bash tool, list the tables that need a description (image, path, name, page, caption,
   footnote):

"${py}" "${tool}" list "${dir}"

2. Open every listed picture with the Read tool, using its "path". Issue all the Reads at once.

3. Work out which table each picture really is. The "caption" and "name" were attached by the
   converter, and it sometimes hangs a caption on the wrong picture or two captions on one picture,
   usually when captions are printed below tables. Compare each picture's contents with all the
   captions to decide its real number ("Table 3"). If its attached caption belongs to a different
   table, the description's first sentence says so, e.g. "The caption printed above this picture
   belongs to Table 2." If the picture is really a figure, use its figure number ("Figure 9").
   A table printed sideways shows up turned in its picture; read it as usual and don't mention the
   turn, because the exported copy is turned upright.

4. For each table, write one plain-text paragraph of roughly 40-120 words, with no markdown and no
   line breaks, that gives:
   - what the table shows or compares, in your own words (add to the caption; don't repeat it);
   - every column header and every row label or row group, copied exactly as printed (names,
     abbreviations, symbols), even when there are many. These are what people will search for;
   - the metric(s) or units reported, if any.
   Never state a value from the table body, a ranking or a conclusion. The values must be read from
   the picture, and a misread number in text is worse than none. Header text that contains numbers
   ("<1K", "GPT-4", "R@5") is fine. If a picture is not actually a table (a figure, an algorithm, a
   bad crop), describe what it shows instead.

5. With the Write tool, write all the descriptions to ${dir}/new_table_labels.json as:

{"tables": [{"image": "images/<file>.jpg", "table": "Table 3", "description": "..."}]}

   using each "image" exactly as step 1 printed it and "table" for the real number from step 3.
   Then store them with the Bash tool:

"${py}" "${tool}" save "${dir}" "${dir}/new_table_labels.json" --model ${model} --delete-input

   If it reports a problem, fix new_table_labels.json and run the same command again. To correct a
   description that is already saved, save the corrected entry the same way; it replaces the old
   one. Never edit the paper's _table_labels.json directly.

6. Run the step 1 command again. It must print [] (every table described). If it still lists
   tables, describe them, write them to new_table_labels.json and save as in step 5. Name anything
   still missing in "problems".

7. Return the summary.`

if (!papers.length) {
  log('No paper folders given. Pass args {papers: [...]}; list them with: python tools/table_labels.py list MinerU/output --dirs')
  return { model, described: 0, papers: [] }
}
if (papers.length < given.length) log(`${given.length - papers.length} entr(ies) in args.papers were not folder paths and were skipped`)

phase('Describe')
const results = await parallel(papers.map((dir) => () =>
  agent(prompt(dir), {
    label: `describe: ${dir.replace(/\/auto$/, '').split('/').pop()}`,
    phase: 'Describe',
    model,
    effort,
    schema: SUMMARY,
  })))

const perPaper = papers.map((dir, i) => ({ dir, ...(results[i] || { described: 0, problems: ['agent failed or was skipped'] }) }))
const described = perPaper.reduce((n, r) => n + (r.described || 0), 0)
const troubled = perPaper.filter((r) => (r.problems || []).length)
log(`${described} tables described in ${papers.length} paper(s); ${troubled.length} paper(s) reported problems`)
return { model, described, papers: perPaper }
