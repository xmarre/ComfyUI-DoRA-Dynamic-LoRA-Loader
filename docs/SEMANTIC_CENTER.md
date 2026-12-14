# State Text Box semantic editing

## Wiring

Use a State Manager Text Box. For library persistence, first connect State Manager output 7 to state_control, select an existing character and prompt, and give each controlled box a distinct role and slot. The default placeholder has no persistent owner. Without a manager, save the workflow to keep the document locally.

1. Connect text to Krea2SemanticTextEncode.text. For Impact wildcards, route text through ImpactWildcardProcessor.wildcard_text and connect both processed text and wildcard_provenance to the encoder. Use a processor that records expansion provenance v1. Keep the existing seed and mode.
2. Connect semantic_selection directly to Krea2SemanticTextEncode.semantic_selection. Connect semantic_policy directly to Krea2TokenGuidance.semantic_policy. These two links require compatible SLRD nodes. No routing nodes are supported on these two control links.
3. Connect the same encoder conditioning to Token Guidance and the sampler's positive input. Retain the existing ASAG connection and stage overrides. Connect Token Guidance to the sampler's ASAG input.
4. Choose **Semantic mode** or **Import nodes**. For a worked example load SLRD's workflows/semantic-center.json. Ordinary text needs neither SLRD nor Impact.

## Editing

To remove semantic mode, first disconnect the semantic selection and policy links. Downstream nodes then use their manual settings. Choose **+ Group** and click the coloured count to select a group. **Edit** switches to **Assign**. Click a word or drag across a phrase. Alt-click or **Assign selection** also works in Edit mode. Repeat to remove a membership. Underlines and tooltips distinguish overlaps. Active group lists individual assignments and provides duplicate, reset, delete, sigma, schedule, block, log gain and strength controls. A blank numeric override inherits the default. The inherited stage follows the global setting. Explicit inherit follows ASAG. Signed residual coefficients have neutral value zero. Gain is neutral at one.

A selected occurrence tracks its UTF-16 range. Text inserted before it shifts it. Internal edits and replacement of the exact range retain membership. Continuing a typed word extends the right edge. Separators and completed wildcard boundaries stop extension. Deleting a target or replacing a larger region drops covered anchors. Use Undo to recover them. Whole-reference selection includes both delimiter pairs. Place the caret inside a reference, focus the wildcard field and select a loaded Impact entry, then use **Replace / insert**. The inventory can be partial in on-demand mode. No expansion occurs here.

First and all selectors use SLRD matching on the executed prompt. Template highlighting is provisional. External plain text carries no annotations. Internal clipboard data transfers fully contained annotations between selections of the same document when the groups still exist. The editor uses CodeMirror transactions for text, annotations and prompt policy. Workflow preferences and saved profile definitions are outside prompt undo.

## Migration and profiles

Before connecting the semantic links, select **Import nodes**. Select the encoder and guidance IDs if several exist. Review assignments, parameters and stages before accepting. A unique literal is anchored to its template spelling with the original occurrence mode. Ambiguous phrases and phrases introduced by expansions remain dynamic selectors. Review dynamic selectors after editing. Unknown group filters, overrides on implicit inline groups and externally driven control widgets require manual review. A failed import keeps the source nodes intact. Legacy text export loses exact occurrence positions. Keep the structured workflow for lossless replay.

Profiles A, B, C or named profiles live on the workflow node. Save stores group settings and global prompt guidance. Apply matches stable IDs, then exact names, keeps existing names and annotations, adds missing groups and leaves unmatched groups in place. Solo preserves earlier enable states until restored. Restore before saving a profile. Execution backend, routing, partition budget, diagnostics and provenance stay with the workflow. ASAG controls execution when connected.

## Persistence and recovery

Editing uses a 350 ms quiet period. Queue preparation drains outstanding writes and checks the selected preset against the local editor. A box update sends only the selected text and semantic document under one revision check. Save connected remains the broad capture action for other settings. A submitted job uses the backend's frozen text and policy. Changing a preset during a write leaves that write bound to its original user, character, prompt, role and slot.

On failure keep the tab open. Retry fetches the latest snapshot. Review any conflicting version before approving replacement. An unacknowledged draft is held in browser memory. Supported browsers warn before closing or reloading a tab with pending drafts; leaving despite the warning discards unacknowledged changes. A failed draft can block another submission in that tab. A missing preset must be restored before it can accept a write. Avoid concurrent broad captures and external edits. Plain legacy writers and timeline document writers cannot change the text of an annotated box without updating its annotations. Timeline descriptors use a separate field and can still be updated without changing the text. A preset switch during queue preparation cancels that submission; queue the new selection again. Keep both extensions current before editing or importing annotated libraries. Older backends cannot protect metadata they do not recognize. Remove semantics explicitly before removing an annotated slot from an otherwise retained preset.

The resolved inspector displays execution results from the connected encoder and guidance nodes. It reports token pieces, row numbers, provenance, overlaps and eligible stages. Check the job ID and actual expansion. A prior result is historical, especially after changing seeds, models or conditioning elsewhere. Cached or very fast executions can omit a new browser event. Use targets_json for an independent record.

## Contract

The box owns text and a sibling semantic_document v1 with id, groups, anchors, encoder and options. A group has id, name, color, enabled and overrides. An anchor has id, group, mode and a half-open UTF-16 range (from, to) or an unanchored phrase for first/all matching. The queue bridge maps boundaries to Unicode code points and creates separate typed selection and policy values before ComfyUI computes ancestor signatures. It excludes editor identities, colours and saved profiles. Managed requests verify an acknowledged revision. Local API requests supply a JSON semantic_snapshot with document and workflow. Replay the original graph, since frozen execution inputs represent the previous job.

Rebuild the pinned editor bundle with npm ci and npm run build in tools/semantic-editor. Runtime loading uses local files only. Run the persistence tests with node --test tests/test_semantic_persistence.mjs. The browser test takes a saved /object_info JSON response, Playwright and optionally a CHROMIUM executable path.
