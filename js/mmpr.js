import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";

const EXTENSIONS = new Set([
    ".safetensors", ".sft", ".ckpt", ".pt", ".pt2", ".pth",
    ".bin", ".pkl", ".gguf", ".onnx",
]);

const state = {
    issues: [],
    panel: null,
    body: null,
    launcher: null,
    scanTimer: null,
    scanToken: 0,
    lastScanCount: 0,
    choiceHistory: [],
};

function normalize(value) {
    return String(value ?? "").replaceAll("\\", "/");
}

function extensionOf(value) {
    const clean = normalize(value).toLowerCase();
    const slash = clean.lastIndexOf("/");
    const dot = clean.lastIndexOf(".");
    if (dot < 0 || dot < slash) return "";
    return clean.slice(dot);
}

function looksLikeModelValue(value) {
    if (typeof value !== "string" || !value.trim()) return false;
    return EXTENSIONS.has(extensionOf(value));
}

function collectModelWidgets() {
    const items = [];

    for (const node of app.graph?._nodes ?? []) {
        for (const widget of node.widgets ?? []) {
            if (!widget || !looksLikeModelValue(widget.value)) continue;

            const rawOptions = widget.options?.values;
            const optionValues = Array.isArray(rawOptions)
                ? rawOptions
                    .filter((value) => typeof value === "string" && looksLikeModelValue(value))
                    .slice(0, 128)
                : [];

            items.push({
                node_id: node.id,
                node_type: node.comfyClass ?? node.type ?? "",
                node_title: node.title ?? node.type ?? "",
                widget_name: widget.name ?? "",
                widget_type: String(widget.type ?? ""),
                value: widget.value,
                option_values: optionValues,
            });
        }
    }

    return items;
}

function findNode(nodeId) {
    return (app.graph?._nodes ?? []).find(
        (node) => String(node.id) === String(nodeId)
    );
}

function findWidget(issue) {
    const node = findNode(issue.node_id);
    if (!node) return { node: null, widget: null };

    const widget = (node.widgets ?? []).find(
        (item) => item?.name === issue.widget_name
    );
    return { node, widget: widget ?? null };
}

async function refreshComfyMissingModels() {
    // Current ComfyUI exposes a native refresh pipeline specifically for the
    // Missing Models system.  This is the clean path: it reloads node
    // definitions and re-runs ComfyUI's own missing-model scan against the
    // graph instead of trying to imitate UI events.
    if (typeof app.refreshMissingModels === "function") {
        try {
            await app.refreshMissingModels();
            return true;
        } catch (error) {
            console.warn("[DIN-MPR] ComfyUI native missing-model refresh failed", error);
        }
    }
    return false;
}

async function reloadCorrectedGraphInPlace() {
    // ComfyUI maintains execution-validation state separately from the Missing
    // Models store. A corrected combo value can therefore be valid while the
    // node remains red. ComfyUI's own loadGraphData(clean=true) resets that
    // execution-error store and rebuilds the graph from its current serialized
    // values. This is the same state transition that makes save/reopen work,
    // but performed invisibly in-place with no browser refresh.
    if (typeof app.loadGraphData !== "function" || !app.graph?.serialize) {
        return false;
    }

    try {
        const graphData = app.graph.serialize();

        // Keep the current viewport and selected node ids.
        const selectedIds = Object.values(app.canvas?.selected_nodes ?? {})
            .map((node) => String(node?.id))
            .filter(Boolean);
        const canvasOffset = app.canvas?.ds?.offset
            ? [...app.canvas.ds.offset]
            : null;
        const canvasScale = app.canvas?.ds?.scale ?? null;

        const activeWorkflow =
            app.extensionManager?.workflow?.activeWorkflow ?? null;

        await app.loadGraphData(
            graphData,
            true,   // clean: resets ComfyUI execution-error state
            false,  // do not restore/fit the view from workflow metadata
            activeWorkflow,
            {
                checkForRerouteMigration: false,
                silentAssetErrors: true,
            }
        );

        if (canvasOffset && app.canvas?.ds?.offset) {
            app.canvas.ds.offset[0] = canvasOffset[0];
            app.canvas.ds.offset[1] = canvasOffset[1];
        }
        if (canvasScale != null && app.canvas?.ds) {
            app.canvas.ds.scale = canvasScale;
        }

        // Restore selection when possible.
        if (app.canvas) {
            app.canvas.deselectAllNodes?.();
            for (const id of selectedIds) {
                const node = (app.graph?._nodes ?? []).find(
                    (candidate) => String(candidate.id) === id
                );
                if (node) app.canvas.selectNode?.(node, true);
            }
            app.canvas.setDirty?.(true, true);
        }

        return true;
    } catch (error) {
        console.warn("[DIN-MPR] In-place corrected-graph reload failed", error);
        return false;
    }
}

function choiceKey(issue) {
    return [String(issue.node_id ?? ""), String(issue.widget_name ?? ""), String(issue.requested ?? "")].join("::");
}

function rememberAmbiguousChoice(issue, selectedPath, originalValue) {
    if (issue.status !== "ambiguous") return;
    const key = choiceKey(issue);
    const existing = state.choiceHistory.find((entry) => entry.key === key);
    const entry = existing ?? {
        key,
        node_id: issue.node_id,
        node_type: issue.node_type,
        node_title: issue.node_title,
        widget_name: issue.widget_name,
        requested: issue.requested,
        originalValue,
        candidates: [...(issue.candidates ?? [])],
        candidate_details: [...(issue.candidate_details ?? [])],
        category: issue.category,
        category_label: issue.category_label,
        search_tier: issue.search_tier,
    };
    entry.selectedPath = selectedPath;
    entry.timestamp = Date.now();
    state.choiceHistory = [entry, ...state.choiceHistory.filter((item) => item.key !== key)].slice(0, 25);
}

function dismissIssue(issue) {
    state.issues = state.issues.filter((item) => !(
        String(item.node_id) === String(issue.node_id)
        && item.widget_name === issue.widget_name
        && item.requested === issue.requested
    ));
    if (state.issues.length) renderIssues();
    else closePanel();
}

async function changeHistoricalChoice(entry, candidate) {
    const issue = {
        node_id: entry.node_id,
        node_type: entry.node_type,
        node_title: entry.node_title,
        widget_name: entry.widget_name,
        requested: entry.requested,
        status: "ambiguous",
        candidates: [...entry.candidates],
        candidate_details: [...(entry.candidate_details ?? [])],
        category: entry.category,
        category_label: entry.category_label,
        search_tier: entry.search_tier,
    };
    const ok = applyCandidate(issue, candidate, {
        rescanAfter: false,
        rememberChoice: false,
        dismissAfterApply: false,
    });
    if (!ok) return false;
    entry.selectedPath = candidate;
    entry.timestamp = Date.now();
    const reloaded = await reloadCorrectedGraphInPlace();
    if (!reloaded) await refreshComfyMissingModels();
    await scanWorkflow(false, { autoApplySingles: true });
    renderIssues();
    return true;
}

async function undoHistoricalChoice(entry) {
    if (!entry.originalValue) return false;
    const issue = {
        node_id: entry.node_id,
        node_type: entry.node_type,
        node_title: entry.node_title,
        widget_name: entry.widget_name,
        requested: entry.requested,
        status: "ambiguous",
        candidates: [...entry.candidates],
        candidate_details: [...(entry.candidate_details ?? [])],
        category: entry.category,
        category_label: entry.category_label,
        search_tier: entry.search_tier,
    };
    const ok = applyCandidate(issue, entry.originalValue, {
        rescanAfter: false,
        rememberChoice: false,
        dismissAfterApply: false,
    });
    if (!ok) return false;
    state.choiceHistory = state.choiceHistory.filter((item) => item.key !== entry.key);
    const reloaded = await reloadCorrectedGraphInPlace();
    if (!reloaded) await refreshComfyMissingModels();
    await scanWorkflow(true, { autoApplySingles: false });
    return true;
}

function applyCandidate(issue, candidate, {
    rescanAfter = true,
    rememberChoice = true,
    dismissAfterApply = true,
} = {}) {
    const { node, widget } = findWidget(issue);

    if (!node || !widget) {
        issue.localStatus = "Node/widget no longer exists";
        renderIssues();
        return false;
    }

    const oldValue = widget.value;

    if (rememberChoice && issue.status === "ambiguous") {
        rememberAmbiguousChoice(issue, candidate, oldValue);
    }

    if (Array.isArray(widget.options?.values)) {
        const exists = widget.options.values.some(
            (value) => normalize(value).toLowerCase() === normalize(candidate).toLowerCase()
        );
        if (!exists) widget.options.values.push(candidate);
    }

    widget.value = candidate;

    try {
        widget.callback?.(candidate, app.canvas, node, [0, 0], null);
    } catch (error) {
        console.warn("[DIN-MPR] Widget callback failed after path replacement", error);
    }

    try {
        node.onWidgetChanged?.(widget.name, candidate, oldValue, widget);
    } catch (error) {
        console.warn("[DIN-MPR] node.onWidgetChanged failed", error);
    }


    try {
        if ("errors" in node) node.errors = null;
        if ("error" in node) node.error = null;
        if ("has_errors" in node) node.has_errors = false;
    } catch (_) {}

    try {
        node.setDirtyCanvas?.(true, true);
        app.canvas?.setDirty?.(true, true);
        app.graph?.setDirtyCanvas?.(true, true);
        app.graph?.change?.();
    } catch (error) {
        console.debug("[DIN-MPR] Graph dirty-state update failed", error);
    }

    issue.localStatus = `Applied: ${candidate}`;
    issue.applied = true;

    if (dismissAfterApply && issue.status === "ambiguous") {
        dismissIssue(issue);
    }

    if (rescanAfter) {
        void (async () => {
            const reloaded = await reloadCorrectedGraphInPlace();
            if (!reloaded) {
                await refreshComfyMissingModels();
            }
            await scanWorkflow(false, { autoApplySingles: true });
        })();
    } else {
        renderIssues();
    }

    return true;
}

async function runComfyRefreshNodeDefinitions() {
    try {
        const manager = app.extensionManager?.command;
        if (manager?.execute) {
            manager.execute("Comfy.RefreshNodeDefinitions");
            return true;
        }
    } catch (error) {
        console.warn("[DIN-MPR] Comfy Refresh Node Definitions command failed", error);
    }

    if (typeof app.refreshComboInNodes === "function") {
        try {
            await app.refreshComboInNodes();
            return true;
        } catch (error) {
            console.warn("[DIN-MPR] refreshComboInNodes fallback failed", error);
        }
    }

    return false;
}

function waitForMs(ms) {
    return new Promise((resolve) => setTimeout(resolve, ms));
}

async function copyText(text) {
    try {
        await navigator.clipboard.writeText(text);
        return true;
    } catch (error) {
        console.warn("[DIN-MPR] Clipboard API failed", error);
        return false;
    }
}

function openPanel() {
    ensurePanel();
    renderIssues();
    state.panel.classList.add("din-mpr-open");
}

function closePanel() {
    state.panel?.classList.remove("din-mpr-open");
}

function ensureLauncher() {
    if (state.launcher) return;

    const button = document.createElement("button");
    button.id = "din-mpr-launcher";
    button.type = "button";
    button.textContent = "DIN-MPR";
    button.title = "Open ComfyUI DIN Model Path Resolver (Ctrl+Shift+M)";
    button.addEventListener("click", openPanel);
    document.body.appendChild(button);
    state.launcher = button;
}

function ensurePanel() {
    if (state.panel) return;

    const style = document.createElement("style");
    style.textContent = `
        #din-mpr-panel {
            position: fixed;
            inset: 7vh 4vw auto auto;
            width: min(900px, 92vw);
            max-height: 86vh;
            z-index: 100000;
            color: var(--fg-color, #ddd);
            background: var(--comfy-menu-bg, #202020);
            border: 1px solid var(--border-color, #555);
            border-radius: 10px;
            box-shadow: 0 14px 45px rgba(0, 0, 0, .5);
            display: none;
            overflow: hidden;
            font: 13px/1.35 Arial, sans-serif;
        }
        #din-mpr-panel.din-mpr-open { display: block; }

        #din-mpr-launcher {
            position: fixed;
            right: 14px;
            bottom: 14px;
            z-index: 99990;
            padding: 7px 10px;
            border-radius: 7px;
            border: 1px solid var(--border-color, #666);
            color: var(--fg-color, #ddd);
            background: var(--comfy-menu-bg, #252525);
            font: 12px/1.2 Arial, sans-serif;
            cursor: pointer;
            opacity: .88;
        }
        #din-mpr-launcher:hover { opacity: 1; }

        #din-mpr-panel button, #din-mpr-panel select {
            font: inherit;
        }
        .din-mpr-head {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 12px 14px;
            border-bottom: 1px solid var(--border-color, #555);
        }
        .din-mpr-title {
            font-size: 16px;
            font-weight: 700;
            flex: 1;
        }
        .din-mpr-actions {
            display: flex;
            gap: 7px;
            flex-wrap: wrap;
        }
        .din-mpr-actions button, .din-mpr-row button {
            color: inherit;
            background: var(--comfy-input-bg, #333);
            border: 1px solid var(--border-color, #666);
            border-radius: 6px;
            padding: 6px 9px;
            cursor: pointer;
        }
        .din-mpr-actions button:hover, .din-mpr-row button:hover {
            filter: brightness(1.18);
        }
        .din-mpr-close {
            font-size: 18px;
            line-height: 1;
            padding: 4px 8px !important;
        }
        .din-mpr-body {
            padding: 10px 14px 14px;
            overflow: auto;
            max-height: calc(86vh - 58px);
        }
        .din-mpr-summary {
            opacity: .82;
            margin: 2px 0 10px;
        }
        .din-mpr-row {
            border: 1px solid var(--border-color, #555);
            border-radius: 8px;
            padding: 10px;
            margin: 9px 0;
        }
        .din-mpr-node {
            font-weight: 700;
            margin-bottom: 4px;
        }
        .din-mpr-path {
            word-break: break-all;
            font-family: Consolas, monospace;
            background: var(--comfy-input-bg, #292929);
            padding: 5px 7px;
            border-radius: 5px;
            margin: 5px 0;
        }
        .din-mpr-meta, .din-mpr-status {
            opacity: .86;
            margin: 4px 0;
        }
        .din-mpr-diagnostics {
            margin: 7px 0 0;
            border-top: 1px dotted var(--border-color, #555);
            padding-top: 6px;
            opacity: .82;
        }
        .din-mpr-diagnostics summary {
            cursor: pointer;
            user-select: none;
        }
        .din-mpr-diag-body {
            white-space: pre-wrap;
            font-family: Consolas, monospace;
            font-size: 12px;
            margin-top: 5px;
        }
        .din-mpr-row-actions {
            display: flex;
            align-items: center;
            gap: 7px;
            flex-wrap: wrap;
            margin-top: 8px;
        }
        .din-mpr-row select {
            min-width: 340px;
            max-width: 100%;
            color: inherit;
            background: var(--comfy-input-bg, #333);
            border: 1px solid var(--border-color, #666);
            border-radius: 6px;
            padding: 6px;
        }
        .din-mpr-history {
            margin-top: 14px;
            padding-top: 12px;
            border-top: 1px solid var(--border-color, #555);
        }
        .din-mpr-history-heading {
            font-weight: 700;
            font-size: 14px;
            margin-bottom: 4px;
        }
    `;
    document.head.appendChild(style);

    const panel = document.createElement("div");
    panel.id = "din-mpr-panel";
    panel.innerHTML = `
        <div class="din-mpr-head">
            <div class="din-mpr-title">ComfyUI DIN Model Path Resolver</div>
            <div class="din-mpr-actions">
                <button data-action="apply-all">Apply All Resolved</button>
                <button data-action="rescan" title="Runs ComfyUI Refresh Node Definitions (R), waits, then rescans model paths">Re-scan Disk</button>
                <button class="din-mpr-close" data-action="close" title="Close">×</button>
            </div>
        </div>
        <div class="din-mpr-body"></div>
    `;
    document.body.appendChild(panel);

    panel.querySelector('[data-action="close"]').addEventListener("click", closePanel);

    panel.querySelector('[data-action="apply-all"]').addEventListener("click", () => {
        let changed = false;
        for (const issue of state.issues) {
            if (
                issue.status === "resolved"
                && issue.recommended
                && !issue.applied
            ) {
                changed = applyCandidate(
                    issue,
                    issue.recommended,
                    { rescanAfter: false }
                ) || changed;
            }
        }
        if (changed) {
            void (async () => {
                const reloaded = await reloadCorrectedGraphInPlace();
                if (!reloaded) {
                    await refreshComfyMissingModels();
                }
                await scanWorkflow(false, { autoApplySingles: true });
            })();
        }
    });

    panel.querySelector('[data-action="rescan"]').addEventListener("click", async () => {
        const button = panel.querySelector('[data-action="rescan"]');
        const original = button.textContent;
        button.disabled = true;

        try {
            button.textContent = "Refreshing ComfyUI…";
            await runComfyRefreshNodeDefinitions();

            button.textContent = "Waiting for refresh…";
            await waitForMs(1250);

            button.textContent = "Refreshing paths…";
            try {
                await api.fetchApi("/mmpr/rebuild", { method: "POST" });
            } catch (error) {
                console.warn("[DIN-MPR] DIN/backend cache clear request failed", error);
            }

            button.textContent = "Re-scanning…";
            await scanWorkflow(true, { autoApplySingles: true });
        } finally {
            button.disabled = false;
            button.textContent = original;
        }
    });


    state.panel = panel;
    state.body = panel.querySelector(".din-mpr-body");

    ensureLauncher();
}

function matchModeLabel(issue) {
    return issue.match_mode === "separator_equivalent"
        ? "separator-equivalent filename"
        : "exact filename";
}

function candidateLabel(issue, detail, index) {
    if (detail?.path) {
        return `${detail.category_label ?? detail.category ?? "Unknown group"} — ${detail.path}`;
    }
    return issue.candidates[index] ?? "";
}

function renderDiagnostics(issue) {
    const details = document.createElement("details");
    details.className = "din-mpr-diagnostics";

    const summary = document.createElement("summary");
    summary.textContent = "Diagnostics";

    const body = document.createElement("div");
    body.className = "din-mpr-diag-body";

    const diagnostics = issue.diagnostics ?? {};
    const lines = [
        `Node class: ${issue.node_type || "(unknown)"}`,
        `Node title: ${issue.node_title || "(none)"}`,
        `Widget: ${issue.widget_name || "(unknown)"}`,
        `Widget type: ${issue.widget_type || "(unknown)"}`,
        `Requested: ${issue.requested || "(empty)"}`,
        `Detected group: ${issue.category_label ?? issue.category ?? "Unknown"}`,
        `Internal group key: ${issue.category ?? "(unknown)"}`,
        `Search tier: ${issue.search_tier ?? "(none)"}`,
        `Registered model groups checked: ${diagnostics.registered_model_groups ?? 0}`,
    ];

    if (Array.isArray(diagnostics.groups_checked) && diagnostics.groups_checked.length) {
        lines.push(`Groups: ${diagnostics.groups_checked.join(", ")}`);
    }
    if (diagnostics.expected_group) {
        lines.push(`Expected group: ${diagnostics.expected_group}`);
    }
    if (diagnostics.note) {
        lines.push(`Note: ${diagnostics.note}`);
    }
    if (issue.reason) {
        lines.push(`Reason: ${issue.reason}`);
    }

    body.textContent = lines.join("\n");
    details.append(summary, body);
    return details;
}

function renderChoiceHistory() {
    if (!state.choiceHistory.length) return null;
    const section = document.createElement("div");
    section.className = "din-mpr-history";

    const heading = document.createElement("div");
    heading.className = "din-mpr-history-heading";
    heading.textContent = "Previous ambiguous choices";
    section.appendChild(heading);

    const note = document.createElement("div");
    note.className = "din-mpr-meta";
    note.textContent = "Reopen DIN-MPR to switch a previous exact-match choice or undo it.";
    section.appendChild(note);

    for (const entry of state.choiceHistory) {
        const row = document.createElement("div");
        row.className = "din-mpr-row";
        const title = document.createElement("div");
        title.className = "din-mpr-node";
        title.textContent = `Node ${entry.node_id}: ${entry.node_title || entry.node_type} — ${entry.widget_name}`;
        const current = document.createElement("div");
        current.className = "din-mpr-status";
        current.textContent = `Current choice: ${entry.selectedPath}`;
        const controls = document.createElement("div");
        controls.className = "din-mpr-row-actions";
        const select = document.createElement("select");
        entry.candidates.forEach((candidate, index) => {
            const option = document.createElement("option");
            option.value = candidate;
            const detail = entry.candidate_details?.[index];
            option.textContent = detail?.path
                ? `${detail.category_label ?? detail.category ?? "Model"} — ${detail.path}`
                : candidate;
            if (normalize(candidate).toLowerCase() === normalize(entry.selectedPath).toLowerCase()) option.selected = true;
            select.appendChild(option);
        });
        const apply = document.createElement("button");
        apply.textContent = "Apply Choice";
        apply.addEventListener("click", async () => {
            apply.disabled = true;
            try { await changeHistoricalChoice(entry, select.value); }
            finally { apply.disabled = false; }
        });
        const undo = document.createElement("button");
        undo.textContent = "Undo";
        undo.title = `Restore previous value: ${entry.originalValue ?? "unavailable"}`;
        undo.disabled = !entry.originalValue;
        undo.addEventListener("click", async () => {
            undo.disabled = true;
            try { await undoHistoricalChoice(entry); }
            finally { undo.disabled = false; }
        });
        controls.append(select, apply, undo);
        row.append(title, current, controls);
        section.appendChild(row);
    }
    return section;
}

function renderIssues() {
    ensurePanel();
    state.body.replaceChildren();

    const summary = document.createElement("div");
    summary.className = "din-mpr-summary";
    summary.textContent =
        `Last scan: ${state.lastScanCount} model-looking widget(s), ${state.issues.length} item(s) needing attention. `
        + `Ctrl+Shift+M reopens this window.`;
    state.body.appendChild(summary);

    if (!state.issues.length) {
        const empty = document.createElement("div");
        empty.textContent = "No unresolved model paths detected.";
        state.body.appendChild(empty);
        const history = renderChoiceHistory();
        if (history) state.body.appendChild(history);
        return;
    }

    for (const issue of state.issues) {
        const row = document.createElement("div");
        row.className = "din-mpr-row";

        const node = document.createElement("div");
        node.className = "din-mpr-node";
        node.textContent =
            `Node ${issue.node_id}: ${issue.node_title || issue.node_type} — ${issue.widget_name}`;

        const requested = document.createElement("div");
        requested.className = "din-mpr-path";
        requested.textContent = issue.requested;

        const meta = document.createElement("div");
        meta.className = "din-mpr-meta";
        meta.textContent =
            `Model group: ${issue.category_label ?? issue.category ?? "Unknown"}`
            + (issue.category ? ` (${issue.category})` : "")
            + (issue.match_mode === "separator_equivalent" ? " | Separator match (-/_)" : "")
            + (issue.search_tier ? ` | Search: ${issue.search_tier}` : "");

        const status = document.createElement("div");
        status.className = "din-mpr-status";
        status.textContent = issue.localStatus
            ?? (
                issue.status === "resolved"
                    ? `${matchModeLabel(issue)} match: ${issue.recommended}`
                    : issue.status === "ambiguous"
                        ? `${issue.candidates.length} ${matchModeLabel(issue)} matches found — select the wanted file`
                        : issue.status === "misplaced"
                            ? `Found outside expected ${issue.expected_category_label ?? issue.expected_category ?? "model"} directory — move it, then Re-scan Disk`
                            : `Not resolved: ${issue.reason ?? issue.status}`
            );

        row.append(node, requested, meta, status);

        const actions = document.createElement("div");
        actions.className = "din-mpr-row-actions";

        if (issue.status === "resolved" && issue.recommended) {
            const apply = document.createElement("button");
            apply.textContent = issue.applied ? "Applied" : "Apply";
            apply.disabled = Boolean(issue.applied);
            apply.addEventListener("click", () => {
                applyCandidate(issue, issue.recommended);
            });

            const copy = document.createElement("button");
            copy.textContent = "Copy Path";
            copy.addEventListener("click", async () => {
                const ok = await copyText(issue.recommended);
                copy.textContent = ok ? "Copied" : "Clipboard failed";
                setTimeout(() => { copy.textContent = "Copy Path"; }, 1200);
            });

            actions.append(apply, copy);
        } else if (issue.status === "ambiguous" && issue.candidates.length) {
            const select = document.createElement("select");
            const details = Array.isArray(issue.candidate_details)
                ? issue.candidate_details
                : [];

            issue.candidates.forEach((candidate, index) => {
                const option = document.createElement("option");
                option.value = candidate;
                option.textContent = candidateLabel(issue, details[index], index);
                select.appendChild(option);
            });

            const apply = document.createElement("button");
            apply.textContent = issue.applied ? "Applied" : "Apply Selected";
            apply.disabled = Boolean(issue.applied);
            apply.addEventListener("click", () => {
                applyCandidate(issue, select.value);
            });

            const copy = document.createElement("button");
            copy.textContent = "Copy Selected";
            copy.addEventListener("click", async () => {
                const ok = await copyText(select.value);
                copy.textContent = ok ? "Copied" : "Clipboard failed";
                setTimeout(() => { copy.textContent = "Copy Selected"; }, 1200);
            });

            actions.append(select, apply, copy);
        }

        if (issue.status === "misplaced") {
            const details = Array.isArray(issue.candidate_details) ? issue.candidate_details : [];

            if (details.length === 1) {
                const detail = details[0];
                const found = document.createElement("div");
                found.className = "din-mpr-path";
                found.textContent = `Found in: ${detail.directory || detail.full_path || detail.path}`;
                row.appendChild(found);

                const folderPath = detail.directory || detail.full_path || detail.path;
                const copyFolder = document.createElement("button");
                copyFolder.textContent = "Copy Found Folder";
                copyFolder.addEventListener("click", async () => {
                    const ok = await copyText(folderPath);
                    copyFolder.textContent = ok ? "Copied" : "Clipboard failed";
                    setTimeout(() => { copyFolder.textContent = "Copy Found Folder"; }, 1200);
                });
                actions.appendChild(copyFolder);
            } else if (details.length > 1) {
                const misplacedSelect = document.createElement("select");
                details.forEach((detail, index) => {
                    const option = document.createElement("option");
                    option.value = String(index);
                    option.textContent = `${detail.category_label ?? detail.category ?? "Unknown"} — ${detail.directory || detail.path}`;
                    misplacedSelect.appendChild(option);
                });
                const copyFolder = document.createElement("button");
                copyFolder.textContent = "Copy Selected Folder";
                copyFolder.addEventListener("click", async () => {
                    const detail = details[Number(misplacedSelect.value)] ?? details[0];
                    const value = detail.directory || detail.full_path || detail.path;
                    const ok = await copyText(value);
                    copyFolder.textContent = ok ? "Copied" : "Clipboard failed";
                    setTimeout(() => { copyFolder.textContent = "Copy Selected Folder"; }, 1200);
                });
                actions.append(misplacedSelect, copyFolder);
            }
        }

        // Every item that still needs user action gets its own copy button.
        if (!["resolved", "ambiguous"].includes(issue.status) && issue.requested) {
            const copyRequested = document.createElement("button");
            copyRequested.textContent = "Copy Missing Path";
            copyRequested.addEventListener("click", async () => {
                const ok = await copyText(issue.requested);
                copyRequested.textContent = ok ? "Copied" : "Clipboard failed";
                setTimeout(() => { copyRequested.textContent = "Copy Missing Path"; }, 1200);
            });
            actions.appendChild(copyRequested);
        }

        if (
            !["resolved", "ambiguous", "misplaced"].includes(issue.status)
            && issue.requested
        ) {
            const search = document.createElement("button");
            search.textContent = "Search Web";
            search.title = `Search the web for "${issue.requested}"`;
            search.addEventListener("click", () => {
                const filename = normalize(issue.requested).split("/").pop();
                const query = encodeURIComponent(`"${filename}"`);
                window.open(
                    `https://www.google.com/search?q=${query}`,
                    "_blank",
                    "noopener,noreferrer"
                );
            });
            actions.appendChild(search);
        }

        if (actions.childNodes.length) row.appendChild(actions);
        row.appendChild(renderDiagnostics(issue));
        state.body.appendChild(row);
    }

    const history = renderChoiceHistory();
    if (history) state.body.appendChild(history);
}

async function scanWorkflow(forceOpen = false, { autoApplySingles = true } = {}) {
    const items = collectModelWidgets();
    const token = ++state.scanToken;
    state.lastScanCount = items.length;

    if (!items.length) {
        state.issues = [];
        if (forceOpen) openPanel();
        else closePanel();
        return;
    }

    let response;
    try {
        response = await api.fetchApi("/mmpr/scan", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ items }),
        });
    } catch (error) {
        console.warn("[DIN-MPR] Scan request failed", error);
        return;
    }

    if (token !== state.scanToken) return;

    if (!response.ok) {
        console.warn("[DIN-MPR] Scan failed", response.status, await response.text());
        return;
    }

    const payload = await response.json();
    let issues = Array.isArray(payload.results) ? payload.results : [];

    if (autoApplySingles) {
        const singles = issues.filter(
            (issue) => issue.status === "resolved" && issue.recommended
        );

        if (singles.length) {
            for (const issue of singles) {
                applyCandidate(issue, issue.recommended, { rescanAfter: false });
            }

            const reloaded = await reloadCorrectedGraphInPlace();
            if (!reloaded) {
                await refreshComfyMissingModels();
            }
            await scanWorkflow(forceOpen, { autoApplySingles: false });
            return;
        }
    }

    state.issues = issues;

    const needsAttention = issues.some(
        (issue) => issue.status !== "resolved"
    );

    if (needsAttention || forceOpen) {
        openPanel();
    } else {
        closePanel();
    }
}

function scheduleScan(delay = 120) {
    clearTimeout(state.scanTimer);
    state.scanTimer = setTimeout(() => {
        scanWorkflow(false);
    }, delay);
}

const OPEN_COMMAND = "ComfyUI.DIN.ModelPathResolver.Open";

app.registerExtension({
    name: "ComfyUI.DIN.ModelPathResolver",

    commands: [
        {
            id: OPEN_COMMAND,
            label: "ComfyUI DIN Model Path Resolver",
            function: () => openPanel(),
        },
    ],

    keybindings: [
        {
            combo: { ctrl: true, shift: true, key: "m" },
            commandId: OPEN_COMMAND,
        },
    ],

    menuCommands: [
        {
            path: ["DIN"],
            commands: [OPEN_COMMAND],
        },
    ],

    async setup() {
        ensurePanel();
        ensureLauncher();
    },

    async afterConfigureGraph() {
        ensurePanel();
        ensureLauncher();

        // Let ComfyUI finish initial graph configuration before DIN repairs
        // deterministic paths.  DIN then asks ComfyUI itself to refresh its
        // Missing Models pipeline.
        scheduleScan(700);
    },
});

console.info("[DIN-MPR] ComfyUI DIN Model Path Resolver loaded — Ctrl+Shift+M to reopen");
