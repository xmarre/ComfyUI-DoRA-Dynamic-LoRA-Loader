import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import "../../scripts/domWidget.js";

const EXT_NAME = "comfyui_dora_dynamic_lora.state_manager";
const NODE_CLASS = "State Manager";
const LEGACY_NODE_CLASS = "DoRA State Manager";
const DORA_LOADER_CLASS = "DoRA Power LoRA Loader";
const DORA_STATE_KIND = "dora_state_manager_state";
const STATE_SCHEMA_VERSION = 3;
const STATE_MANAGER_CONTROL_KIND = "state_manager_control";
const STATE_TEXT_CLASS = "State Manager Text Box";
const STATE_TEXT_DISPLAY_CLASS = "State Text Box";
const STATE_SEED_CLASS = "State Manager Seed";
const STATE_SEED_DISPLAY_CLASS = "State Seed";
const CUSTOM_WIDGET_INPUT = "state_manager_ui";
const CUSTOM_WIDGET_TYPE = "DORA_STATE_MANAGER_UI";
const STATE_WIDGET = "state_json";
const UI_STATE_WIDGET = "ui_state_json";
const SELECTED_CHARACTER_WIDGET = "selected_character_id";
const SELECTED_PROMPT_WIDGET = "selected_prompt_id";
const STYLE_ID = "dora-state-manager-style";
const MIN_WIDGET_HEIGHT = 560;
const MIN_NODE_WIDTH = 820;
const MIN_NODE_HEIGHT = 720;
const THUMBNAIL_SUBFOLDER = "dora_state_manager";
const AUTO_STRENGTH_DEVICE_CHOICES = ["auto", "cpu", "gpu"];
const DORA_LOADER_GLOBAL_DEFAULTS = Object.freeze({
  stack_enabled: true,
  verbose: false,
  log_unloaded_keys: false,
  broadcast_auto_scale: true,
  broadcast_modulations: true,
  broadcast_include_dora_scale: false,
  broadcast_scale: 1.0,
  dora_decompose_debug: false,
  dora_decompose_debug_n: 30,
  dora_decompose_debug_stack_depth: 10,
  dora_slice_fix: true,
  dora_adaln_swap_fix: true,
  zimage_lumina2_compat: true,
  auto_strength_enabled: false,
  auto_strength_device: "gpu",
  auto_strength_ratio_floor: 0.30,
  auto_strength_ratio_ceiling: 1.50,
  auto_strength_residual_beta: 0.50,
  auto_strength_depth_trend: 0.0,
});
const OUTPUT_NAMES = {
  control: ["state_control"],
  // Legacy/runtime outputs remain readable for compatibility, but Save/Load connected
  // should primarily use the control edge so editable prompt/seed widgets are not
  // replaced by linked runtime values.
  lora: ["dora_state", "selected_lora_stack"],
  positive: ["positive_prompt_template", "positive_prompt"],
  negative: ["negative_prompt_template", "negative_prompt"],
  settings: ["settings_json", "state_settings"],
  seed: ["seed"],
  image: ["character_image"],
  fileimagePrefix: ["fileimage_prefix"],
};
const TEXT_WIDGET_NAMES = ["text", "prompt", "positive", "negative", "string", "value", "wildcard", "wildcards", "wildcard_text", "populated_text"];
const STATE_TEXT_OUTPUT_NAMES = ["text"];
const STATE_TEXT_SLOT_WIDGET = "state_slot";
const TEXT_BOX_ROLE_CHOICES = ["positive", "negative", "generic"];
const POSITIVE_HINT_RE = /positive|pos|prompt/i;
const NEGATIVE_HINT_RE = /negative|neg/i;
const SEED_HINT_RE = /seed|noise_seed|rgthree|control_after_generate|randomize|variation|subseed/i;
const SKIP_SETTING_NODE_RE = /clip text encode|conditioning|preview|reroute/i;
const STATE_SEED_MIN = -1125899906842624;
const STATE_SEED_MAX = 1125899906842624;
const STATE_SEED_RANDOM = -1;
const STATE_SEED_INCREMENT = -2;
const STATE_SEED_DECREMENT = -3;
const STATE_SEED_SPECIALS = [STATE_SEED_RANDOM, STATE_SEED_INCREMENT, STATE_SEED_DECREMENT];
const LAST_SEED_BUTTON_LABEL = "♻️ (Use Last Queued Seed)";
const LIBRARY_API = "/dora_dynamic_lora/state-library";
const BINDING_KIND = "dora_state_manager_binding";
const BINDING_VERSION = 1;
const SELECTION_MIRROR_PROPERTY = "dora_state_manager_selection_v1";
const DISTRIBUTION_SAFE_PROPERTY = "dora_state_manager_distribution_safe_serialization";
const LOCAL_SELECTION_BINDING_PROPERTY = "dora_state_manager_local_selection_binding_v1";
const LOCAL_SELECTION_STORAGE_PREFIX = "dora_state_manager_local_selection_v1";
const QUEUE_SESSION_MAX_AGE_MS = 30000;

const PROMPT_DOCUMENT_SCHEMA_VERSION = 1;
const PROMPT_DOCUMENT_FORMATS = ["inherit", "fixed", "list", "timeline"];
const PROMPT_DOCUMENT_ROUTINGS = ["logical_chunks", "physical_timeline"];

const promptTransportProviderClient = {
  loaded: false,
  loading: null,
  provider: null,
  orderingContract: "",
};

const dsmQueueSession = {
  active: false,
  total: 1,
  nextIndex: 0,
  startedAt: 0,
  promptPools: new Map(),
};

const stateLibraryClient = {
  userId: "default",
  revision: 0,
  state: { version: STATE_SCHEMA_VERSION, characters: [] },
  canonical: "[]",
  pending: [],
  writing: false,
  writePromise: null,
  blocked: false,
  lastAppliedNode: null,
  nodes: new Set(),
};


function structuredCloneCompat(value) {
  if (typeof structuredClone === "function") return structuredClone(value);
  return JSON.parse(JSON.stringify(value));
}

function safeJsonParse(raw, fallback) {
  if (raw && typeof raw === "object") return structuredCloneCompat(raw);
  if (typeof raw !== "string" || !raw.trim()) return structuredCloneCompat(fallback);
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : structuredCloneCompat(fallback);
  } catch {
    return structuredCloneCompat(fallback);
  }
}

function makeId(_prefix) {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  const bytes = new Uint8Array(16);
  globalThis.crypto?.getRandomValues?.(bytes);
  if (!bytes.some(Boolean)) {
    for (let index = 0; index < bytes.length; index++) bytes[index] = Math.floor(Math.random() * 256);
  }
  bytes[6] = (bytes[6] & 0x0f) | 0x40;
  bytes[8] = (bytes[8] & 0x3f) | 0x80;
  const hex = [...bytes].map((value) => value.toString(16).padStart(2, "0")).join("");
  return `${hex.slice(0, 8)}-${hex.slice(8, 12)}-${hex.slice(12, 16)}-${hex.slice(16, 20)}-${hex.slice(20)}`;
}

function cleanId(value, fallback) {
  const text = String(value ?? "")
    .trim()
    .replace(/[^A-Za-z0-9_.:-]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return text || fallback;
}

function defaultPrompt(name = "Default Character") {
  return {
    id: "default_prompt",
    name: String(name || "Default Character"),
    positive: "",
    negative: "",
    text_boxes: [
      { role: "positive", slot: "default", label: "Default positive", text: "" },
      { role: "negative", slot: "default", label: "Default negative", text: "" },
    ],
    settings: {},
    reference_image: {},
    fileimage_prefix: "",
  };
}

function normalizeTextRole(value, fallback = "generic") {
  const text = String(value ?? fallback).trim().toLowerCase();
  if (text.includes("positive") || text === "pos") return "positive";
  if (text.includes("negative") || text === "neg") return "negative";
  return TEXT_BOX_ROLE_CHOICES.includes(text) ? text : fallback;
}

function isTextRoleKey(value) {
  return TEXT_BOX_ROLE_CHOICES.includes(normalizeTextRole(value, ""));
}

function normalizeTextSlot(value, fallback = "default") {
  return cleanId(value, fallback);
}

function normalizePromptDocument(raw, { preserveFuture = true } = {}) {
  if (raw == null) return null;
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    throw new Error("prompt_document must be an object");
  }
  const schemaVersion = raw.schema_version;
  if (typeof schemaVersion !== "number" || !Number.isInteger(schemaVersion) || schemaVersion < 1) {
    throw new Error("prompt_document schema_version is invalid");
  }
  if (schemaVersion !== PROMPT_DOCUMENT_SCHEMA_VERSION) {
    if (preserveFuture) return structuredCloneCompat(raw);
    throw new Error(`Unsupported prompt_document schema ${schemaVersion}.`);
  }

  const format = String(raw.format ?? "").trim().toLowerCase();
  if (!PROMPT_DOCUMENT_FORMATS.includes(format)) {
    throw new Error("prompt_document format is invalid");
  }
  const out = { schema_version: PROMPT_DOCUMENT_SCHEMA_VERSION, format };
  if (format !== "timeline") {
    if (raw.routing != null || raw.geometry != null) {
      throw new Error("Non-Timeline prompt documents cannot carry routing or geometry.");
    }
    return out;
  }

  const routing = String(raw.routing ?? "").trim();
  if (!PROMPT_DOCUMENT_ROUTINGS.includes(routing)) {
    throw new Error("Timeline prompt_document routing is invalid.");
  }
  out.routing = routing;
  if (routing === "physical_timeline") {
    if (raw.geometry != null) {
      throw new Error("Physical Timeline prompt documents cannot carry logical geometry.");
    }
    return out;
  }

  const geometry = raw.geometry;
  if (!geometry || typeof geometry !== "object" || Array.isArray(geometry)) {
    throw new Error("Logical Timeline prompt documents require geometry.");
  }
  const chunks = geometry.chunks;
  if (typeof chunks !== "number" || !Number.isInteger(chunks) || chunks < 1 || chunks > 16) {
    throw new Error("Logical Timeline chunks must be in 1..16.");
  }
  if (typeof geometry.chunk_seconds !== "string") {
    throw new Error("chunk_seconds must be an unsigned decimal string.");
  }
  const secondsText = geometry.chunk_seconds.trim();
  if (!/^(?:0|[1-9]\d*)(?:\.\d+)?$/.test(secondsText)) {
    throw new Error("chunk_seconds must be an unsigned decimal string.");
  }
  const seconds = Number(secondsText);
  if (!Number.isFinite(seconds) || seconds <= 0) {
    throw new Error("chunk_seconds must be positive.");
  }
  const normalizedSeconds = secondsText.includes(".")
    ? secondsText.replace(/0+$/, "").replace(/\.$/, "")
    : secondsText;
  out.geometry = { chunks, chunk_seconds: normalizedSeconds };
  return out;
}

function inheritedPromptDocument() {
  return { schema_version: PROMPT_DOCUMENT_SCHEMA_VERSION, format: "inherit" };
}

async function loadPromptTransportProvider() {
  if (promptTransportProviderClient.loaded) return promptTransportProviderClient.provider;
  if (promptTransportProviderClient.loading) return promptTransportProviderClient.loading;
  promptTransportProviderClient.loading = (async () => {
    try {
      const payload = await stateLibraryRequest("/prompt-document-provider");
      promptTransportProviderClient.provider =
        payload?.provider && typeof payload.provider === "object"
          ? structuredCloneCompat(payload.provider)
          : null;
      promptTransportProviderClient.orderingContract = String(payload?.ordering_contract || "");
    } catch {
      promptTransportProviderClient.provider = null;
      promptTransportProviderClient.orderingContract = "";
    } finally {
      promptTransportProviderClient.loaded = true;
      promptTransportProviderClient.loading = null;
      for (const node of stateLibraryClient.nodes) scheduleRender(node);
    }
    return promptTransportProviderClient.provider;
  })();
  return promptTransportProviderClient.loading;
}

async function previewPromptTransportText(text) {
  return stateLibraryRequest("/prompt-document-provider/inspect", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text: String(text ?? "") }),
  });
}

async function requestLogicalTimelineSkeleton(chunks, chunkSeconds) {
  return stateLibraryRequest("/prompt-document-provider/logical-skeleton", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      chunks,
      chunk_seconds: chunkSeconds,
    }),
  });
}


function promptDocumentProviderLimits() {
  const provider = promptTransportProviderClient.provider;
  const chunks = provider?.chunks;
  const seconds = provider?.chunk_seconds;
  return {
    chunkMin: Number.isFinite(Number(chunks?.min)) ? Number(chunks.min) : null,
    chunkMax: Number.isFinite(Number(chunks?.max)) ? Number(chunks.max) : null,
    secondsMin: Number.isFinite(Number(seconds?.min)) ? Number(seconds.min) : null,
    secondsMax: Number.isFinite(Number(seconds?.max)) ? Number(seconds.max) : null,
  };
}


function promptDocumentEditor(node, box) {
  const panel = document.createElement("div");
  panel.className = "dsm-stack-box";

  let current = null;
  let futureSchema = false;
  let malformedMetadata = false;
  if (Object.prototype.hasOwnProperty.call(box, "prompt_document")) {
    try {
      current = normalizePromptDocument(box.prompt_document, { preserveFuture: true });
      futureSchema = current?.schema_version !== PROMPT_DOCUMENT_SCHEMA_VERSION;
    } catch {
      current = structuredCloneCompat(box.prompt_document);
      malformedMetadata = true;
    }
  }
  const status = document.createElement("div");
  status.className = "dsm-muted";

  if (futureSchema || malformedMetadata) {
    status.textContent = malformedMetadata
      ? "Prompt interpretation metadata is malformed for the supported schema; it is preserved unchanged until explicitly replaced."
      : `Prompt interpretation metadata uses unsupported schema ${String(current?.schema_version ?? "unknown")}; it is preserved unchanged.`;
    panel.append(
      status,
      makeButton("Replace metadata with Inherit", async () => {
        try {
          await updateManagedPromptDocument(node, null, {
            text: box.text,
            prompt_document: inheritedPromptDocument(),
            role: box.role,
            slot: box.slot,
            label: box.label,
          });
        } catch (err) {
          setStatus(node, `Prompt interpretation update failed: ${err?.message || err}`);
        }
      }),
    );
    return panel;
  }

  const descriptor = current || inheritedPromptDocument();
  status.textContent = current
    ? "Saved prompt interpretation metadata."
    : "No prompt interpretation metadata is saved; runtime behavior inherits the consumer's existing parsing.";

  const format = makeSelect(
    [
      { value: "inherit", label: "Legacy / consumer" },
      { value: "fixed", label: "Fixed" },
      { value: "list", label: "List" },
      { value: "timeline", label: "Timeline" },
    ],
    descriptor.format,
    () => {},
  );
  const routing = makeSelect(
    [
      { value: "", label: "Choose routing…" },
      { value: "logical_chunks", label: "Logical chunks" },
      { value: "physical_timeline", label: "Physical timeline" },
    ],
    descriptor.routing || "",
    () => {},
  );
  const chunks = makeInput(
    descriptor.geometry?.chunks ?? "",
    () => {},
    { type: "number", step: "1", min: "1", max: "16" },
  );
  const seconds = makeInput(
    descriptor.geometry?.chunk_seconds ?? "",
    () => {},
    { type: "text", inputMode: "decimal", placeholder: "e.g. 7" },
  );

  const provider = promptTransportProviderClient.provider;
  const limits = promptDocumentProviderLimits();
  const providerNote = document.createElement("div");
  providerNote.className = "dsm-muted";
  const previewNote = document.createElement("div");
  previewNote.className = "dsm-muted";
  const orderingVerified = promptTransportProviderClient.orderingContract === "ordered-impact-v1";
  providerNote.textContent = provider
    ? (
        orderingVerified
          ? `Detected Continuum provider v${provider.provider_version}; logical chunks ${limits.chunkMin ?? "?"}–${limits.chunkMax ?? "?"}, chunk duration ${limits.secondsMin ?? "?"}–${limits.secondsMax ?? "?"}s. Ordered Impact transport was verified when provider status was loaded; queue-time ordering is revalidated for every request.`
          : `Detected Continuum provider v${provider.provider_version}, but ordered Impact transport was not verified when provider status was loaded. Interpretation metadata can be saved; queue-time verification remains authoritative.`
      )
    : "No compatible Continuum prompt-transport provider is currently advertised; metadata can be saved, but managed sequence verification remains unavailable until a compatible consumer is installed.";

  const preview = makeButton("Preview parsing", async () => {
    try {
      const result = await previewPromptTransportText(box.text);
      if (!result?.available) {
        previewNote.textContent = "No compatible Continuum prompt parser is currently available.";
      } else if (format.value === "timeline") {
        if (result.valid) {
          const count = Array.isArray(result.structure?.sections)
            ? result.structure.sections.length
            : 0;
          previewNote.textContent =
            `Continuum parser: valid ${result.classification || "timeline"} structure with ${count} outer section${count === 1 ? "" : "s"}.`;
        } else {
          previewNote.textContent =
            `Continuum parser: Timeline structure is not valid (${result.error || "unrecognized structure"}). Saving the text remains allowed; runtime will use the existing diagnostic fallback policy.`;
        }
      } else {
        previewNote.textContent =
          `Continuum parser classifies the current text as ${result.classification || "unknown"}; saved ${format.value} intent remains authoritative.`;
      }
    } catch (err) {
      previewNote.textContent = `Prompt preview failed: ${err?.message || err}`;
    }
  });

  const insertSkeleton = makeButton("Insert empty Timeline skeleton", async () => {
    try {
      if (format.value !== "timeline" || routing.value !== "logical_chunks") {
        throw new Error("Choose Timeline with Logical chunks before inserting a skeleton.");
      }
      if (String(box.text ?? "").trim()) {
        throw new Error("Skeleton insertion requires an empty text box and will not overwrite existing prompt text.");
      }
      const next = normalizePromptDocument({
        schema_version: PROMPT_DOCUMENT_SCHEMA_VERSION,
        format: "timeline",
        routing: "logical_chunks",
        geometry: {
          chunks: Number(chunks.value),
          chunk_seconds: String(seconds.value || "").trim(),
        },
      }, { preserveFuture: false });
      const result = await requestLogicalTimelineSkeleton(
        next.geometry.chunks,
        next.geometry.chunk_seconds,
      );
      if (!result?.available) {
        throw new Error("No compatible Continuum prompt provider is currently available.");
      }
      if (result.supported !== true) {
        throw new Error("The installed Continuum provider does not expose logical Timeline skeleton rendering.");
      }
      if (result.error) throw new Error(result.error);
      if (typeof result.text !== "string" || !result.text) {
        throw new Error("Continuum returned an invalid logical Timeline skeleton.");
      }
      await updateManagedPromptDocument(node, null, {
        text: result.text,
        prompt_document: next,
        role: box.role,
        slot: box.slot,
        label: box.label,
      });
    } catch (err) {
      setStatus(node, `Timeline skeleton insertion failed: ${err?.message || err}`);
    }
  });

  const save = makeButton("Save interpretation", async () => {
    try {
      let next;
      if (format.value !== "timeline") {
        next = normalizePromptDocument({
          schema_version: PROMPT_DOCUMENT_SCHEMA_VERSION,
          format: format.value,
        }, { preserveFuture: false });
      } else {
        if (!routing.value) throw new Error("Choose Timeline routing before saving.");
        const raw = {
          schema_version: PROMPT_DOCUMENT_SCHEMA_VERSION,
          format: "timeline",
          routing: routing.value,
        };
        if (routing.value === "logical_chunks") {
          raw.geometry = {
            chunks: Number(chunks.value),
            chunk_seconds: String(seconds.value || "").trim(),
          };
        }
        next = normalizePromptDocument(raw, { preserveFuture: false });
        if (routing.value === "logical_chunks" && provider) {
          const chunkValue = Number(next.geometry.chunks);
          const secondsValue = Number(next.geometry.chunk_seconds);
          if (
            (limits.chunkMin != null && chunkValue < limits.chunkMin)
            || (limits.chunkMax != null && chunkValue > limits.chunkMax)
            || (limits.secondsMin != null && secondsValue < limits.secondsMin)
            || (limits.secondsMax != null && secondsValue > limits.secondsMax)
          ) {
            throw new Error(
              `Logical Timeline geometry is outside the installed consumer limits (${limits.chunkMin}–${limits.chunkMax} chunks, ${limits.secondsMin}–${limits.secondsMax}s).`,
            );
          }
        }
      }
      await updateManagedPromptDocument(node, null, {
        text: box.text,
        prompt_document: next,
        role: box.role,
        slot: box.slot,
        label: box.label,
      });
    } catch (err) {
      setStatus(node, `Prompt interpretation update failed: ${err?.message || err}`);
    }
  });

  panel.append(
    status,
    labelledControl("Interpretation", format),
    labelledControl("Timeline routing", routing),
    labelledControl("Logical chunks", chunks),
    labelledControl("Chunk seconds", seconds),
    providerNote,
    previewNote,
    preview,
    insertSkeleton,
    save,
  );
  return panel;
}


function defaultTextBox(role = "positive", slot = "default", text = "") {
  const normalizedRole = normalizeTextRole(role, "generic");
  const normalizedSlot = normalizeTextSlot(slot, "default");
  const labelRole = normalizedRole.charAt(0).toUpperCase() + normalizedRole.slice(1);
  return {
    role: normalizedRole,
    slot: normalizedSlot,
    label: `${labelRole} ${normalizedSlot}`,
    text: String(text ?? ""),
  };
}

function textBoxKey(role, slot) {
  return `${normalizeTextRole(role, "generic")}::${normalizeTextSlot(slot, "default")}`;
}

// Drafts belong to persistent identities. A delayed request never resolves a live selection.
const boxDrafts = new Map();
let boxTimer, boxWrite;
function warnPendingBoxWrites(event) {
  if (!boxDrafts.size) return;
  event.preventDefault();
  event.returnValue = "";
}
function updateBoxExitGuard() {
  if (typeof window === "undefined") return;
  if (boxDrafts.size) window.addEventListener("beforeunload", warnPendingBoxWrites);
  else window.removeEventListener("beforeunload", warnPendingBoxWrites);
}
function boxOwner(node, manager = node.getInputNode?.(node.inputs?.findIndex(i => i.name === "state_control"))) {
  if (!isStateManagerNode(manager)) return null;
  const w = getWidgets(manager);
  const c = widgetValue(w.characterWidget, ""), p = widgetValue(w.promptWidget, "");
  const role = getStateTextRole(node), slot = getStateTextSlot(node, role);
  const user = stateLibraryClient.userId;
  return { manager, c, p, role, slot, user, key: JSON.stringify([user,c,p,role,slot]) };
}

function semanticBox(node) {
  return !!(node.__semantic || node.properties?.semantic_document ||
    node.outputs?.slice(1,3).some(output => output.links?.length));
}

function storedBox(owner, snapshot = stateLibraryClient.state) {
  const prompt = snapshot.characters.find(c => c.id === owner.c)?.prompts.find(p => p.id === owner.p);
  if (!prompt) throw new Error("Select an existing persistent character and prompt before editing.");
  return findPromptTextBox(prompt, owner.role, owner.slot, {allowRoleFallback:false});
}

function boxValue(box) {
  return {text: box?.text ?? "", semantic_document: box?.semantic_document ?? null};
}

function restoreBox(node, manager, force = false) {
  if (!node.__center) return;
  if (!node.graph && !manager) return;
  const owner = boxOwner(node, manager);
  if (!owner) {
    if (!node.inputs?.some(i => i.name === "state_control" && i.link != null)) {
      if (node.__boxKey && node.__semantic) node.properties.semantic_document = node.__semantic;
      node.__boxKey = null;
      node.__center.load(extractTextFromNode(node), node.properties?.semantic_document, "Local workflow");
    }
    return;
  }
  if (selectionIsDefault(owner.c, owner.p)) {
    if (force || node.__boxKey !== owner.key) {
      const switching = node.__boxKey && node.__boxKey !== owner.key;
      node.__boxKey = owner.key;
      node.__boxBase = null;
      const source = switching ? getPromptText(defaultCharacter().prompts[0], owner.role, owner.slot) : extractTextFromNode(node);
      node.__center.load(source, switching?null:node.properties?.semantic_document,
        "Default preset · select a persistent preset to autosave");
    }
    return;
  }
  try {
    const draft = boxDrafts.get(owner.key);
    const saved = storedBox(owner);
    const base = boxValue(saved);
    if (!force && owner.key === node.__boxKey) {
      // Keep local transactions and undo history intact while a draft is pending.
      // A clean editor, however, must follow authoritative changes to this slot.
      if (draft || node.__boxError || canonicalJson(base) === canonicalJson(node.__boxBase)) return;
      const local = {text: extractTextFromNode(node), semantic_document: node.__semantic ?? null};
      if (canonicalJson(local) !== canonicalJson(node.__boxBase)) {
        node.__boxError = true;
        node.__center.status("Conflict — saved preset changed while local text was unsaved. Retry or load the saved preset.");
        return;
      }
    }
    node.__boxBase = draft?.base ?? base;
    const value = draft?.value ?? node.__boxBase;
    if (!saved && !draft && extractTextFromNode(node)) {
      node.__boxKey = owner.key;
      node.__center.load(extractTextFromNode(node), node.properties.semantic_document, "Unsaved slot · edit to create");
      return;
    }
    node.__boxKey = owner.key;
    delete node.properties.semantic_document;
    widgetByExactName(node,"text").value = value.text;
    node.__center.load(value.text, value.semantic_document, draft?.error || (draft ? "Unsaved changes" : "Saved"));
  } catch (e) {
    node.__boxKey = null;
    node.__center.status(e.message);
  }
}

function restoreManagerBoxes(manager) {
  for (const n of getControlledNodes(manager).filter(isStateTextNode)) restoreBox(n, manager);
}

function editBox(node, text, doc) {
  const owner = boxOwner(node);
  const value = {text, semantic_document: doc ?? null};
  widgetByExactName(node,"text").value = text;
  node.__semantic = doc;
  markNodeDirty(node);
  if (!owner) {
    if (node.inputs?.some(i => i.name === "state_control" && i.link != null) || node.__boxKey) {
      node.__center.status("Save failed — reconnect the State Manager");
      node.__boxError = true;
      return;
    }
    if (doc) node.properties.semantic_document = doc;
    else delete node.properties.semantic_document;
    node.__center.status("Local workflow");
    return;
  }
  if (selectionIsDefault(owner.c, owner.p)) {
    if (doc) node.properties.semantic_document = doc;
    else delete node.properties.semantic_document;
    node.__boxError = false;
    node.__center.status("Default preset · select a persistent preset to autosave");
    return;
  }
  try {
    if (getControlledNodes(owner.manager).some(peer => peer !== node && isStateTextNode(peer) &&
          getStateTextRole(peer)===owner.role && getStateTextSlot(peer,owner.role)===owner.slot))
      throw new Error("Assign a unique State slot before editing duplicate Text Boxes.");
    if (owner.key !== node.__boxKey) throw new Error("Reload the selected preset before editing.");
    let draft = boxDrafts.get(owner.key);
    if (draft && draft.node !== node) throw new Error("Another Text Box is editing this slot.");
    if (!draft) {
      draft = {owner, node, base:node.__boxBase ?? boxValue(storedBox(owner))};
      boxDrafts.set(owner.key, draft);
      updateBoxExitGuard();
    }
    draft.value = value;
    node.__boxError = false;
    node.__center.status(draft.error || "Unsaved changes");
    clearTimeout(boxTimer);
    boxTimer = setTimeout(() => flushBoxes().catch(() => {}), 350);
  } catch (e) {
    node.__boxError = true;
    node.__center.status("Save failed — " + e.message);
  }
}

// Install a narrow receipt only over its exact acknowledged base revision.
function installBoxReceipt(receipt, owner, value) {
  if (receipt?.kind !== "semantic_box_receipt_v1" || receipt.user_id !== owner.user ||
      stateLibraryClient.userId !== owner.user || receipt.previous_revision !== stateLibraryClient.revision ||
      receipt.revision !== receipt.previous_revision + 1 ||
      receipt.character_id !== owner.c || receipt.prompt_id !== owner.p ||
      receipt.box?.role !== owner.role || receipt.box?.slot !== owner.slot ||
      canonicalJson(boxValue(receipt.box)) !== canonicalJson(value)) return false;
  function patch(state) {
    const character = state?.characters?.find(c=>c.id===owner.c);
    const prompt = character?.prompts?.find(p=>p.id===owner.p);
    if (!prompt) return false;
    const boxes = (prompt.text_boxes || []).slice();
    const index = boxes.findIndex(b=>b.role===owner.role && b.slot===owner.slot);
    if (index<0) boxes.push(structuredCloneCompat(receipt.box));
    else boxes[index]=structuredCloneCompat(receipt.box);
    const next = {...prompt,text_boxes:boxes,positive:receipt.positive,negative:receipt.negative};
    const updated = {...character,prompts:character.prompts.map(p=>p===prompt?next:p)};
    state.characters=state.characters.map(c=>c===character?updated:c);
    return true;
  }
  if (!patch(stateLibraryClient.state)) return false;
  stateLibraryClient.revision=receipt.revision;
  stateLibraryClient.canonical=null; // computed only when a broad library write needs it
  for (const manager of stateLibraryClient.nodes) {
    if (!manager.__dsm) continue;
    if (!patch(manager.__dsm.state)) refreshNodeFromLibrary(manager);
    else {
      restoreManagerBoxes(manager);
      const w=getWidgets(manager);
      if (widgetValue(w.characterWidget,"")===owner.c) scheduleRender(manager);
    }
  }
  return true;
}

async function writeBoxes(scope = null) {
  for (const [key, draft] of boxDrafts) {
    if (scope && !scope.has(key)) continue;
    const {node, owner, value} = draft;
    const show = message => { if (node.__boxKey === key) node.__center?.status(message); };
    if (draft.error) continue;
    try {
      await flushPendingLibraryWrites();
      if (owner.user !== stateLibraryClient.userId ||
          canonicalJson(boxValue(storedBox(owner))) !== canonicalJson(draft.base)) {
        throw new Error("Conflict — preset changed. Review before retry.");
      }
      show("Saving…");
      const {c,p,role,slot} = owner;
      const send = () => stateLibraryRequest(
        `/characters/${encodeURIComponent(c)}/prompts/${encodeURIComponent(p)}/semantic-box`, {
          method:"PUT", headers:{"Content-Type":"application/json"},
          body:JSON.stringify({...value,role,slot,expected_user:owner.user,expected_revision:stateLibraryClient.revision,
            receipt:"semantic_box_v1"})
        });
      let snapshot;
      let installedFull=false;
      try { snapshot = await send(); }
      catch (error) {
        if (error.status !== 409) throw error;
        const latest = await stateLibraryRequest();
        if (latest?.user_id !== owner.user || stateLibraryClient.userId !== owner.user ||
            !installLibrarySnapshot(latest)) throw error;
        installedFull=true;
        refreshAllNodesFromLibrary();
        const remote = boxValue(storedBox(owner,latest));
        // A lost response may have committed this exact value. Otherwise retry
        // once only if this slot still equals the original base.
        if (canonicalJson(remote) === canonicalJson(value)) snapshot = latest;
        else if (canonicalJson(remote) === canonicalJson(draft.base)) snapshot = await send();
        else throw error;
      }
      if (snapshot?.kind === "semantic_box_receipt_v1") {
        if (!installBoxReceipt(snapshot,owner,value)) {
          // A concurrent full snapshot may have advanced the local revision.
          // Reconcile from the authoritative store rather than applying a stale patch.
          snapshot=await stateLibraryRequest();
          if (snapshot?.user_id !== owner.user || stateLibraryClient.userId !== owner.user ||
              canonicalJson(boxValue(storedBox(owner,snapshot))) !== canonicalJson(value) ||
              !installLibrarySnapshot(snapshot)) throw new Error("Snapshot mismatch. Review and retry.");
          installedFull=true;
        }
      } else {
        if (snapshot?.user_id !== owner.user || stateLibraryClient.userId !== owner.user ||
            canonicalJson(boxValue(storedBox(owner,snapshot))) !== canonicalJson(value) ||
            !installLibrarySnapshot(snapshot)) throw new Error("Snapshot mismatch. Review and retry.");
        installedFull=true;
      }
      draft.base = value;
      if (node.__boxKey === key) node.__boxBase = value;
      stateLibraryClient.lastAppliedNode = null;
      if (value === draft.value) {
        boxDrafts.delete(key);
        updateBoxExitGuard();
        show("Saved");
        for (const manager of stateLibraryClient.nodes) {
          for (const peer of getControlledNodes(manager).filter(isStateTextNode)) {
            if (peer !== node && peer.__boxKey === key && !peer.__boxError) restoreBox(peer,manager,true);
          }
        }
      } else show("Unsaved changes");
      if (installedFull) refreshAllNodesFromLibrary();
    } catch (e) {
      draft.error = (e.status === 409 ? "Conflict — " : "Save failed — ") + e.message;
      show(draft.error);
    }
  }
}

async function flushBoxes(scope = null) {
  if (!scope) clearTimeout(boxTimer);
  const relevant = () => [...boxDrafts.entries()].filter(([key]) => !scope || scope.has(key)).map(([,d]) => d);
  while ((!scope && boxWrite) || relevant().some(d => !d.error)) {
    if (!boxWrite) boxWrite = writeBoxes(scope).finally(() => { boxWrite = null; });
    await boxWrite;
  }
  const failed = relevant().find(d => d.error);
  if (failed) throw stateManagerQueueBlocked(failed.error + " Use Retry or Discard in the Text Box.");
}

function recoverableDraft(node) {
  return boxDrafts.get(node.__boxKey) || [...boxDrafts.values()].find(d => d.error && d.node === node)
    || [...boxDrafts.values()].find(d => d.error);
}

async function discardBox(node) {
  const draft = recoverableDraft(node);
  if (!draft) return restoreBox(node, undefined, true);
  if (boxWrite) await boxWrite;
  if (boxDrafts.get(draft.owner.key) !== draft) {
    node.__center?.status("Draft already saved");
    return;
  }
  if (!confirm("Discard unsaved changes for " + draft.owner.c + "/" + draft.owner.p + " (" + draft.owner.role + "/" + draft.owner.slot + ")?")) return;
  boxDrafts.delete(draft.owner.key);
  updateBoxExitGuard();
  for (const manager of stateLibraryClient.nodes) {
    for (const peer of getControlledNodes(manager).filter(isStateTextNode)) {
      if (peer.__boxKey === draft.owner.key) restoreBox(peer,manager,true);
    }
  }
  if (node.__boxKey !== draft.owner.key) node.__center?.status("Draft discarded");
}

function exportBoxDraft(node) {
  const draft = recoverableDraft(node);
  if (!draft) throw new Error("No pending draft to export.");
  const {c,p,role,slot,user} = draft.owner;
  if(user!==stateLibraryClient.userId)throw new Error("Return to the draft's library user before exporting its contents.");
  const data = JSON.stringify({character:c,prompt:p,role,slot,user,...draft.value},null,2);
  const url = URL.createObjectURL(new Blob([data],{type:"application/json"}));
  const link = document.createElement("a");
  link.href = url; link.download = "state-text-draft.json"; link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function retryBox(node) {
  const draft = recoverableDraft(node);
  if (draft && boxWrite) await boxWrite;
  if (draft && boxDrafts.get(draft.owner.key) !== draft) return;
  if (draft && draft.owner.user !== stateLibraryClient.userId)
    throw new Error("Return to the draft's library user or discard the draft.");
  if (draft && draft.owner.key !== node.__boxKey &&
      !confirm("Retry the failed save for another preset? " + draft.owner.c + "/" + draft.owner.p)) return;
  if (!draft) return editBox(node, extractTextFromNode(node), node.__semantic);
  const snapshot = await stateLibraryRequest();
  if (snapshot.user_id !== draft.owner.user || stateLibraryClient.userId !== draft.owner.user)
    throw new Error("This draft belongs to another library user. Export or discard it, or return to its user.");
  const remote = boxValue(storedBox(draft.owner,snapshot));
  if (canonicalJson(remote) !== canonicalJson(draft.base) &&
      canonicalJson(remote) !== canonicalJson(draft.value) &&
      !confirm("Replace this saved version with your local draft?\n" + JSON.stringify(remote,null,2))) return;
  if (!installLibrarySnapshot(snapshot)) throw new Error("Reload the library.");
  if (canonicalJson(remote) === canonicalJson(draft.value)) {
    boxDrafts.delete(draft.owner.key);
    updateBoxExitGuard();
    if (draft.node.__boxKey === draft.owner.key) restoreBox(draft.node,undefined,true);
    refreshAllNodesFromLibrary();
    return;
  }
  draft.base = remote;
  draft.error = null;
  await flushBoxes(new Set([draft.owner.key]));
}

function mountCenter(node) {
  if (node.__center || node.__centerReady || !node.addDOMWidget) return;
  const widget = widgetByExactName(node,"text");
  if (!widget) return;
  const generation = (node.__centerGeneration || 0) + 1;
  node.__centerGeneration = generation;
  if (!node.__centerLifecycle) {
    node.__centerLifecycle = true;
    chainNodeCallback(node,"onRemoved",() => {
      node.__centerGeneration++;
      node.__center?.destroy();
      node.__center = null;
      node.__centerReady = null;
    });
  }
  node.__centerReady = import("./semantic/center.js").then(({mount}) => {
    if (node.__centerGeneration !== generation) return;
    node.properties ||= {};
    node.__center = mount(node, widget, api, {
      change:(text,doc) => editBox(node,text,doc),
      retry:() => retryBox(node),
      discard:() => discardBox(node),
      exportDraft:() => exportBoxDraft(node),
      snapshot:() => {
        const owner=boxOwner(node);
        return owner?{user:owner.user,expected_box:boxValue({text:extractTextFromNode(node),semantic_document:node.__semantic})}:{};
      },
    });
    restoreBox(node, undefined, true);
  }).catch(e => {
    if (node.__centerGeneration === generation) node.__centerReady = null;
    console.error("Semantic editor unavailable",e);
  });
}

function normalizeTextBox(raw, index = 0) {
  if (raw == null) return null;
  const src = raw && typeof raw === "object" && !Array.isArray(raw) ? raw : { text: raw };
  const role = normalizeTextRole(src.role ?? src.kind ?? src.type, "generic");
  const slot = normalizeTextSlot(src.slot ?? src.id ?? src.name, role === "generic" ? `text_${index + 1}` : "default");
  const result = {
    role,
    slot,
    label: String(src.label ?? src.name ?? `${role} ${slot}`).trim() || `${role} ${slot}`,
    text: String(src.text ?? src.value ?? src.prompt ?? ""),
  };
  if (src.semantic_document) result.semantic_document = structuredCloneCompat(src.semantic_document);
  if (Object.prototype.hasOwnProperty.call(src, "prompt_document")) {
    try {
      result.prompt_document = normalizePromptDocument(src.prompt_document, { preserveFuture: true });
    } catch {
      // Never silently erase metadata from a future/stale client snapshot.
      result.prompt_document = structuredCloneCompat(src.prompt_document);
    }
  }
  return result;
}

function rawTextBoxesFromPrompt(prompt) {
  const p = prompt && typeof prompt === "object" ? prompt : {};
  const raw = p.text_boxes ?? p.textBoxes ?? p.prompt_boxes ?? p.promptBoxes;
  const out = [];
  if (Array.isArray(raw)) {
    out.push(...raw);
  } else if (raw && typeof raw === "object") {
    for (const [key, value] of Object.entries(raw)) {
      const roleKey = isTextRoleKey(key);
      if (value && typeof value === "object" && !Array.isArray(value)) {
        const merged = { ...value };
        if (roleKey && merged.role == null) merged.role = key;
        else if (!roleKey && merged.slot == null) merged.slot = key;
        out.push(merged);
      } else {
        out.push(roleKey ? { role: key, text: value } : { slot: key, text: value });
      }
    }
  }
  return out;
}

function normalizePromptTextBoxes(prompt) {
  const p = prompt && typeof prompt === "object" ? prompt : {};
  const legacyPositive = String(p.positive ?? p.positive_prompt ?? "");
  const legacyNegative = String(p.negative ?? p.negative_prompt ?? "");
  const raw = rawTextBoxesFromPrompt(p);
  const boxes = [];
  const used = new Set();
  raw.forEach((box, index) => {
    const normalized = normalizeTextBox(box, index);
    if (!normalized) return;
    const base = normalized.slot;
    let slot = base;
    let suffix = 2;
    while (used.has(textBoxKey(normalized.role, slot))) slot = `${base}_${suffix++}`;
    normalized.slot = slot;
    used.add(textBoxKey(normalized.role, normalized.slot));
    boxes.push(normalized);
  });

  const hadRawBoxes = raw.length > 0;
  const upsertLegacy = (role, text) => {
    const key = textBoxKey(role, "default");
    const existing = boxes.find((box) => textBoxKey(box.role, box.slot) === key);
    if (existing) {
      if (text && !existing.text) existing.text = text;
      return;
    }
    if (text || !hadRawBoxes) boxes.push(defaultTextBox(role, "default", text));
  };

  upsertLegacy("positive", legacyPositive);
  upsertLegacy("negative", legacyNegative);
  return boxes;
}

function findPromptTextBox(prompt, role, slot, { allowRoleFallback = true } = {}) {
  const boxes = normalizePromptTextBoxes(prompt);
  const normalizedRole = normalizeTextRole(role, "generic");
  const normalizedSlot = normalizeTextSlot(slot, "default");
  const exact = boxes.find((box) => box.role === normalizedRole && normalizeTextSlot(box.slot, "default") === normalizedSlot);
  if (exact || !allowRoleFallback) return exact || null;
  return boxes.find((box) => box.role === normalizedRole && normalizeTextSlot(box.slot, "default") === "default") || boxes.find((box) => box.role === normalizedRole) || null;
}

function syncPromptTextMirror(prompt) {
  if (!prompt || typeof prompt !== "object") return prompt;
  const boxes = normalizePromptTextBoxes(prompt);
  const positive = boxes.find((box) => box.role === "positive" && box.slot === "default") || boxes.find((box) => box.role === "positive");
  const negative = boxes.find((box) => box.role === "negative" && box.slot === "default") || boxes.find((box) => box.role === "negative");
  prompt.text_boxes = boxes;
  prompt.positive = String(positive?.text ?? prompt.positive ?? "");
  prompt.negative = String(negative?.text ?? prompt.negative ?? "");
  return prompt;
}

function setPromptTextBox(prompt, role, slot, text, label = "") {
  const boxes = normalizePromptTextBoxes(prompt);
  const normalizedRole = normalizeTextRole(role, "generic");
  const normalizedSlot = normalizeTextSlot(slot, "default");
  let box = boxes.find((item) => item.role === normalizedRole && normalizeTextSlot(item.slot, "default") === normalizedSlot);
  if (!box) {
    box = defaultTextBox(normalizedRole, normalizedSlot, text);
    boxes.push(box);
  }
  box.text = String(text ?? "");
  if (label) box.label = String(label).trim() || box.label;
  prompt.text_boxes = boxes;
  syncPromptTextMirror(prompt);
  return box;
}

function getPromptText(prompt, role, slot = "default") {
  const box = findPromptTextBox(prompt, role, slot);
  if (box) return box.text;
  if (normalizeTextRole(role, "generic") === "positive") return String(prompt?.positive ?? "");
  if (normalizeTextRole(role, "generic") === "negative") return String(prompt?.negative ?? "");
  return "";
}

function defaultLoaderStack(slot = "default", label = "Default loader") {
  return {
    slot: normalizeLoaderSlot(slot, "default"),
    label: String(label || slot || "Default loader"),
    loras: [],
    loader_globals: {},
  };
}

function defaultCharacter() {
  const stack = defaultLoaderStack();
  return {
    id: "default_character",
    name: "Default Character",
    thumbnail: {},
    loader_stacks: [stack],
    // Legacy/default stack mirror. Kept for old workflows and old consumers.
    loras: stack.loras,
    loader_globals: stack.loader_globals,
    prompts: [defaultPrompt("Default Character")],
  };
}

function defaultState() {
  return { version: STATE_SCHEMA_VERSION, characters: [defaultCharacter()] };
}

function defaultUiState() {
  return { version: 1, panel: "prompts", status: "" };
}

function stripBackupRestoreStatus(uiState) {
  return normalizeUiState(uiState || defaultUiState());
}

function normalizeNumber(value, fallback = 1.0) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function normalizeInteger(value, fallback = 0) {
  if (typeof value === "boolean") return fallback;
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(0, Math.min(Number.MAX_SAFE_INTEGER, Math.floor(n)));
}

function normalizeSeedInteger(value, fallback = 0) {
  if (typeof value === "boolean") return fallback;
  const n = Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(STATE_SEED_MIN, Math.min(STATE_SEED_MAX, Math.floor(n)));
}

function isStateSeedSpecial(value) {
  return STATE_SEED_SPECIALS.includes(normalizeSeedInteger(value, 0));
}

function generateStateManagerRuntimeSeed() {
  return Math.floor(Math.random() * STATE_SEED_MAX) + 1;
}

function normalizeBoolean(value, fallback = false) {
  if (typeof value === "boolean") return value;
  if (value == null) return fallback;
  if (typeof value === "string") {
    const normalized = value.trim().toLowerCase();
    if (["1", "true", "yes", "on"].includes(normalized)) return true;
    if (["0", "false", "no", "off", ""].includes(normalized)) return false;
    return fallback;
  }
  return Boolean(value);
}

function normalizeDevice(value) {
  const text = String(value ?? "gpu").trim().toLowerCase();
  return AUTO_STRENGTH_DEVICE_CHOICES.includes(text) ? text : "gpu";
}

function normalizeSettings(value) {
  const parsed = value && typeof value === "object" && !Array.isArray(value)
    ? structuredCloneCompat(value) : safeJsonParse(value, {});
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
  // Ignore legacy saved seeds: independent seed nodes own all randomness.
  for (const key of ["seed", "noise_seed", "rgthree_seed"]) delete parsed[key];
  if (Array.isArray(parsed.nodes)) {
    parsed.nodes = parsed.nodes.flatMap((item) => {
      if (!item || typeof item !== "object") return [];
      const snap = structuredCloneCompat(item);
      if (!snap.widgets || typeof snap.widgets !== "object") return [];
      for (const key of Object.keys(snap.widgets)) {
        if (/seed/i.test(key)) delete snap.widgets[key];
      }
      const identity = snap.identity || {};
      if (/\bseed\b/i.test([identity.comfyClass, identity.type, identity.title].join(" "))) delete snap.widgets.value;
      delete snap.seed;
      delete snap.seed_widgets;
      delete snap.is_seed_node;
      return Object.keys(snap.widgets).length ? [snap] : [];
    });
  }
  return parsed;
}

function normalizeThumbnail(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    const url = String(value ?? "").trim();
    return url ? { url } : {};
  }
  const filename = String(value.filename ?? "").trim();
  const subfolder = String(value.subfolder ?? "").trim();
  const type = String(value.type ?? "input").trim() || "input";
  const url = String(value.url ?? "").trim();
  const cacheKey = String(value.cacheKey ?? value.hash ?? value.etag ?? value.updatedAt ?? value.version ?? "").trim();
  if (filename) return cacheKey ? { filename, subfolder, type, cacheKey } : { filename, subfolder, type };
  if (url) return { url };
  return {};
}

function thumbnailUrl(thumbnail) {
  const t = normalizeThumbnail(thumbnail);
  if (t.url) return t.url;
  if (!t.filename) return "";
  const params = new URLSearchParams();
  params.set("filename", t.filename);
  if (t.subfolder) params.set("subfolder", t.subfolder);
  params.set("type", t.type || "input");
  if (t.cacheKey) params.set("cache_key", t.cacheKey);
  return api.apiURL(`/view?${params.toString()}`);
}

function normalizeLoaderGlobals(globalsIn) {
  const src = globalsIn && typeof globalsIn === "object" ? globalsIn : {};
  const out = {};
  for (const key of [
    "stack_enabled",
    "verbose",
    "log_unloaded_keys",
    "broadcast_auto_scale",
    "broadcast_modulations",
    "broadcast_include_dora_scale",
    "dora_decompose_debug",
    "dora_slice_fix",
    "dora_adaln_swap_fix",
    "zimage_lumina2_compat",
    "auto_strength_enabled",
  ]) {
    if (Object.prototype.hasOwnProperty.call(src, key)) out[key] = normalizeBoolean(src[key]);
  }
  for (const key of ["broadcast_scale", "auto_strength_ratio_floor", "auto_strength_ratio_ceiling"]) {
    if (!Object.prototype.hasOwnProperty.call(src, key)) continue;
    const fallback = key === "broadcast_scale"
      ? DORA_LOADER_GLOBAL_DEFAULTS.broadcast_scale
      : DORA_LOADER_GLOBAL_DEFAULTS[key];
    const value = normalizeNumber(src[key], fallback);
    out[key] = key === "broadcast_scale" ? value : Math.max(0, value);
  }
  if (
    Object.prototype.hasOwnProperty.call(out, "auto_strength_ratio_floor")
    || Object.prototype.hasOwnProperty.call(out, "auto_strength_ratio_ceiling")
  ) {
    let floor = Object.prototype.hasOwnProperty.call(out, "auto_strength_ratio_floor")
      ? out.auto_strength_ratio_floor
      : DORA_LOADER_GLOBAL_DEFAULTS.auto_strength_ratio_floor;
    let ceiling = Object.prototype.hasOwnProperty.call(out, "auto_strength_ratio_ceiling")
      ? out.auto_strength_ratio_ceiling
      : DORA_LOADER_GLOBAL_DEFAULTS.auto_strength_ratio_ceiling;
    if (ceiling < floor) [floor, ceiling] = [ceiling, floor];
    out.auto_strength_ratio_floor = floor;
    out.auto_strength_ratio_ceiling = ceiling;
  }
  for (const key of ["auto_strength_residual_beta", "auto_strength_depth_trend"]) {
    if (!Object.prototype.hasOwnProperty.call(src, key)) continue;
    out[key] = Math.max(0, Math.min(1, normalizeNumber(src[key], DORA_LOADER_GLOBAL_DEFAULTS[key])));
  }
  for (const key of ["dora_decompose_debug_n", "dora_decompose_debug_stack_depth"]) {
    if (Object.prototype.hasOwnProperty.call(src, key)) out[key] = Math.floor(normalizeNumber(src[key], key === "dora_decompose_debug_n" ? 30 : 10));
  }
  if (Object.prototype.hasOwnProperty.call(src, "auto_strength_device")) out.auto_strength_device = normalizeDevice(src.auto_strength_device);
  return out;
}

function normalizeLoaderSlot(value, fallback = "default") {
  const text = String(value ?? "")
    .trim()
    .replace(/[^A-Za-z0-9_.:-]+/g, "_")
    .replace(/^_+|_+$/g, "");
  return text || fallback;
}

function normalizeLoaderStack(stack, index = 0) {
  const src = stack && typeof stack === "object" ? stack : {};
  const slot = normalizeLoaderSlot(src.slot ?? src.id ?? src.name, `loader_${index + 1}`);
  const label = String(src.label ?? src.name ?? slot).trim() || slot;
  const rowsIn = Array.isArray(src.loras) ? src.loras : Array.isArray(src.rows) ? src.rows : [];
  return {
    slot,
    label,
    loras: rowsIn.map(normalizeLoraRow).filter(Boolean),
    loader_globals: normalizeLoaderGlobals(src.loader_globals ?? src.globals),
  };
}

function normalizeLoaderStacks(character) {
  const c = character && typeof character === "object" ? character : {};
  const raw = [];
  if (Array.isArray(c.loader_stacks)) {
    raw.push(...c.loader_stacks);
  } else if (c.loader_stacks && typeof c.loader_stacks === "object") {
    for (const [slot, stack] of Object.entries(c.loader_stacks)) {
      if (stack && typeof stack === "object") raw.push({ ...stack, slot: stack.slot ?? slot });
    }
  }

  const stacks = [];
  const used = new Set();
  raw.forEach((stack, index) => {
    const normalized = normalizeLoaderStack(stack, index);
    let slot = normalized.slot;
    const base = slot;
    let suffix = 2;
    while (used.has(slot)) slot = `${base}_${suffix++}`;
    used.add(slot);
    normalized.slot = slot;
    stacks.push(normalized);
  });

  const legacyGlobals = normalizeLoaderGlobals({
    ...(c.globals && typeof c.globals === "object" ? c.globals : {}),
    ...(c.loader_globals && typeof c.loader_globals === "object" ? c.loader_globals : {}),
  });
  if (!stacks.length) {
    stacks.push({
      slot: "default",
      label: "Default loader",
      loras: Array.isArray(c.loras) ? c.loras.map(normalizeLoraRow).filter(Boolean) : [],
      loader_globals: legacyGlobals,
    });
  } else if (Object.keys(legacyGlobals).length) {
    const primary = stacks.find((stack) => normalizeLoaderSlot(stack.slot, "default") === "default") || stacks[0];
    if (primary && !Object.keys(primary.loader_globals || {}).length) primary.loader_globals = legacyGlobals;
  }
  return stacks;
}

function syncLegacyLoaderMirror(character) {
  const stacks = normalizeLoaderStacks(character);
  character.loader_stacks = stacks;
  const primary = stacks.find((stack) => stack.slot === "default") || stacks[0] || defaultLoaderStack();
  character.loras = primary.loras || [];
  character.loader_globals = primary.loader_globals || {};
  return character;
}

function getCharacterLoaderStacks(character) {
  syncLegacyLoaderMirror(character);
  return character.loader_stacks;
}

function findCharacterLoaderStack(character, slot, { allowFallback = true } = {}) {
  const stacks = getCharacterLoaderStacks(character);
  const wanted = normalizeLoaderSlot(slot, "default");
  const exact = stacks.find((stack) => normalizeLoaderSlot(stack.slot, "default") === wanted);
  if (exact) return exact;
  if (!allowFallback) return null;
  return stacks.find((stack) => stack.slot === "default") || stacks[0] || null;
}

function updateCharacterLoaderGlobals(character, stackOrSlot, patch) {
  const slot = normalizeLoaderSlot(
    typeof stackOrSlot === "string" ? stackOrSlot : stackOrSlot?.slot,
    "default"
  );
  const stack = findCharacterLoaderStack(character, slot, { allowFallback: false });
  if (!stack) return {};
  const current = normalizeLoaderGlobals(stack.loader_globals || {});
  stack.loader_globals = normalizeLoaderGlobals({ ...current, ...(patch || {}) });
  syncLegacyLoaderMirror(character);
  return stack.loader_globals;
}

function setCharacterLoaderStack(character, stack) {
  const normalized = normalizeLoaderStack(stack, getCharacterLoaderStacks(character).length);
  const stacks = getCharacterLoaderStacks(character);
  const index = stacks.findIndex((existing) => normalizeLoaderSlot(existing.slot, "default") === normalized.slot);
  if (index >= 0) stacks[index] = normalized;
  else stacks.push(normalized);
  syncLegacyLoaderMirror(character);
  return normalized;
}

function loaderStackActiveRowCount(stack) {
  return (stack?.loras || []).filter((row) => row.enabled && row.name && row.name !== "None").length;
}

function normalizeLoraRow(row) {
  const r = row && typeof row === "object" ? row : {};
  const strengthModel = normalizeNumber(r.strength_model ?? r.strengthModel ?? r.strength, 1.0);
  const strengthClip = normalizeNumber(r.strength_clip ?? r.strengthClip ?? r.strengthTwo, strengthModel);
  return {
    enabled: r.enabled !== undefined ? normalizeBoolean(r.enabled, true) : r.on !== undefined ? normalizeBoolean(r.on, true) : true,
    name: String(r.name ?? r.lora ?? r.lora_name ?? "None").trim() || "None",
    strength_model: strengthModel,
    strength_clip: strengthClip,
  };
}

function normalizePrompt(prompt, index, nameOverride = "") {
  const p = prompt && typeof prompt === "object" ? prompt : {};
  const fallbackName = `Character ${index + 1}`;
  const normalized = syncPromptTextMirror({
    id: cleanId(p.id, `prompt_${index + 1}`),
    name: String(nameOverride || p.name || fallbackName).trim() || fallbackName,
    positive: String(p.positive ?? p.positive_prompt ?? ""),
    negative: String(p.negative ?? p.negative_prompt ?? ""),
    text_boxes: normalizePromptTextBoxes(p),
    settings: normalizeSettings(p.settings),
    reference_image: normalizeThumbnail(p.reference_image ?? p.referenceImage ?? p.prompt_image ?? p.image),
    fileimage_prefix: String(p.fileimage_prefix ?? p.filename_prefix ?? p.file_image_prefix ?? "").trim(),
  });
  if (p.__dsm_ephemeral) normalized.__dsm_ephemeral = true;
  return normalized;
}

function normalizeCharacter(character, index, { migrateLegacyPresetNames = false } = {}) {
  const c = character && typeof character === "object" ? character : {};
  const name = String(c.name ?? `Character ${index + 1}`).trim() || `Character ${index + 1}`;
  const prompts = Array.isArray(c.prompts)
    ? c.prompts.map((prompt, promptIndex) => normalizePrompt(prompt, promptIndex, migrateLegacyPresetNames ? name : "")).filter(Boolean)
    : [];
  const normalized = {
    id: cleanId(c.id, `character_${index + 1}`),
    name,
    thumbnail: normalizeThumbnail(c.thumbnail),
    loader_stacks: normalizeLoaderStacks(c),
    prompts: prompts.length ? prompts : [defaultPrompt(name)],
  };
  if (c.__dsm_ephemeral) normalized.__dsm_ephemeral = true;
  return syncLegacyLoaderMirror(normalized);
}


function normalizeState(raw) {
  const parsed = safeJsonParse(raw, defaultState());
  const charsIn = Array.isArray(parsed.characters) ? parsed.characters : [];
  const migrateLegacyPresetNames = Number(parsed.version ?? 0) < STATE_SCHEMA_VERSION;
  const characters = charsIn
    .map((character, index) => normalizeCharacter(character, index, { migrateLegacyPresetNames }))
    .filter(Boolean);
  return { version: STATE_SCHEMA_VERSION, characters: characters.length ? characters : [defaultCharacter()] };
}

function updatePromptName(state, characterId, promptId, value) {
  const nextState = normalizeState(state);
  const character = nextState.characters.find((item) => item.id === characterId);
  const promptIndex = character?.prompts.findIndex((item) => item.id === promptId) ?? -1;
  if (!character || promptIndex < 0) return nextState;

  const prompt = { ...character.prompts[promptIndex] };
  prompt.name = String(value ?? "").trim() || prompt.name;
  character.prompts[promptIndex] = prompt;
  return nextState;
}

function deleteStateCharacter(state, characterId) {
  const nextState = normalizeState(state);
  const characterIndex = nextState.characters.findIndex((item) => item.id === characterId);
  const character = nextState.characters[characterIndex];
  if (!character || character.__dsm_ephemeral) {
    const durableState = normalizeState({ version: STATE_SCHEMA_VERSION, characters: persistentCharacters(nextState) });
    const selection = selectionIdsForState(durableState);
    return { state: durableState, ...selection, deleted: false };
  }
  nextState.characters.splice(characterIndex, 1);
  if (!nextState.characters.length) {
    return {
      state: defaultState(),
      characterId: "default_character",
      promptId: "default_prompt",
      deleted: true,
    };
  }
  const nextCharacter = nextState.characters[Math.min(characterIndex, nextState.characters.length - 1)];
  return {
    state: nextState,
    characterId: nextCharacter.id,
    promptId: nextCharacter.prompts[0].id,
    deleted: true,
  };
}

function deletePromptPreset(state, characterId, promptId) {
  const nextState = normalizeState(state);
  const characterIndex = nextState.characters.findIndex((item) => item.id === characterId);
  const character = nextState.characters[characterIndex];
  const promptIndex = character?.prompts.findIndex((item) => item.id === promptId) ?? -1;
  const prompt = character?.prompts[promptIndex];
  if (!character || character.__dsm_ephemeral || !prompt || prompt.__dsm_ephemeral) {
    const durableState = normalizeState({ version: STATE_SCHEMA_VERSION, characters: persistentCharacters(nextState) });
    const selection = selectionIdsForState(durableState, character?.__dsm_ephemeral ? "" : characterId, "");
    return { state: durableState, ...selection, deleted: false };
  }

  if (character.prompts.length > 1) {
    character.prompts.splice(promptIndex, 1);
    const nextPrompt = character.prompts[Math.min(promptIndex, character.prompts.length - 1)];
    return {
      state: nextState,
      characterId: character.id,
      promptId: nextPrompt.id,
      deleted: true,
      removedCharacter: false,
    };
  }

  return { ...deleteStateCharacter(nextState, characterId), removedCharacter: true };
}

function normalizeIdList(value) {
  if (Array.isArray(value)) return value.map((item) => cleanId(item, "")).filter(Boolean);
  if (typeof value === "string") {
    return value.split(/[\n,]+/g).map((item) => cleanId(item, "")).filter(Boolean);
  }
  return [];
}

function normalizeUiState(raw) {
  const parsed = safeJsonParse(raw, defaultUiState());
  return {
    version: 2,
    panel: ["prompts", "character", "loras", "settings", "queue"].includes(parsed.panel) ? parsed.panel : "prompts",
    status: String(parsed.status ?? ""),
    queue_prompt_wildcard: normalizeBoolean(parsed.queue_prompt_wildcard ?? parsed.prompt_wildcard_enabled, false),
    queue_character_wildcard: normalizeBoolean(parsed.queue_character_wildcard ?? parsed.character_wildcard_enabled, false),
    queue_character_ids: normalizeIdList(parsed.queue_character_ids ?? parsed.selected_character_ids),
  };
}

function serializeState(state) {
  return JSON.stringify(normalizeState(state), null, 0);
}

function serializeUiState(uiState) {
  return JSON.stringify(stripBackupRestoreStatus(uiState), null, 0);
}

function serializeWorkflowUiState(uiState) {
  const normalized = normalizeUiState(uiState);
  return JSON.stringify({
    version: 2,
    queue_prompt_wildcard: normalized.queue_prompt_wildcard,
    queue_character_wildcard: normalized.queue_character_wildcard,
    queue_character_ids: normalized.queue_character_ids,
  });
}

function canonicalJson(value) {
  const canonicalize = (item) => {
    if (Array.isArray(item)) return item.map(canonicalize);
    if (!item || typeof item !== "object") return item;
    return Object.fromEntries(
      Object.keys(item).sort().map((key) => [key, canonicalize(item[key])])
    );
  };
  return JSON.stringify(canonicalize(value));
}

function defaultBinding() {
  return { version: BINDING_VERSION, kind: BINDING_KIND };
}

function serializeBinding() {
  return JSON.stringify(defaultBinding());
}

function parseLegacyEmbeddedState(raw) {
  const parsed = safeJsonParse(raw, null);
  return parsed && Array.isArray(parsed.characters) ? parsed : null;
}

function isDefaultStateValue(value) {
  try {
    return canonicalJson(normalizeState(value)) === canonicalJson(normalizeState(defaultState()));
  } catch {
    return true;
  }
}

function persistentCharacters(state) {
  return normalizeState(state).characters
    .filter((character) => character.id !== "default_character" && !character.__dsm_ephemeral)
    .map((character) => ({
      ...character,
      prompts: character.prompts.filter((prompt) => !prompt.__dsm_ephemeral),
    }))
    .filter((character) => character.prompts.length);
}

function materializeEditedDefault(state, characterId, promptId) {
  const normalized = normalizeState(state);
  const defaultIndex = normalized.characters.findIndex((character) => character.id === "default_character");
  if (defaultIndex < 0) return { state: normalized, characterId, promptId };
  const character = normalized.characters[defaultIndex];
  if (canonicalJson(character) === canonicalJson(defaultCharacter())) return { state: normalized, characterId, promptId };
  const oldPromptId = String(promptId || "");
  character.id = makeId("character");
  const promptIds = new Map();
  character.prompts = character.prompts.map((prompt) => {
    const id = makeId("prompt");
    promptIds.set(String(prompt.id || ""), id);
    return { ...prompt, id };
  });
  return {
    state: normalized,
    characterId: String(characterId || "") === "default_character" ? character.id : characterId,
    promptId: promptIds.get(oldPromptId) || character.prompts[0]?.id || "",
  };
}

async function stateLibraryRequest(path = "", options = {}) {
  const response = await api.fetchApi(`${LIBRARY_API}${path}`, options);
  let payload = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    const error = new Error(payload?.error || `State Manager library request failed (${response.status}).`);
    error.status = response.status;
    error.payload = payload;
    throw error;
  }
  return payload;
}

function installLibrarySnapshot(snapshot, { force = false } = {}) {
  const characters = Array.isArray(snapshot?.characters) ? snapshot.characters : [];
  const revision = Math.max(0, Number(snapshot?.revision) || 0);
  if (!force && revision < stateLibraryClient.revision) return false;
  stateLibraryClient.userId = String(snapshot?.user_id || stateLibraryClient.userId || "default");
  stateLibraryClient.revision = revision;
  stateLibraryClient.state = { version: STATE_SCHEMA_VERSION, characters: structuredCloneCompat(characters) };
  stateLibraryClient.canonical = canonicalJson(characters);
  stateLibraryClient.blocked = false;
  return true;
}

function currentLibraryCanonical() {
  return stateLibraryClient.canonical ??= canonicalJson(stateLibraryClient.state.characters);
}

function selectionIsDefault(characterId, promptId) {
  return ["", "default_character"].includes(String(characterId || ""))
    && ["", "default_prompt"].includes(String(promptId || ""));
}

function stateViewForSelection(characterId, promptId) {
  const characters = Array.isArray(stateLibraryClient.state?.characters)
    ? stateLibraryClient.state.characters.map((character, index) => normalizeCharacter(character, index)).filter(Boolean)
    : [];
  const state = { version: STATE_SCHEMA_VERSION, characters };
  if (selectionIsDefault(characterId, promptId)) {
    return normalizeState({ version: STATE_SCHEMA_VERSION, characters: [defaultCharacter(), ...state.characters] });
  }
  const character = state.characters.find((item) => item.id === characterId);
  const prompt = character?.prompts?.find((item) => item.id === promptId);
  if (character && prompt) return state;
  if (character) {
    character.prompts.unshift({
      ...defaultPrompt("Selected prompt preset is not available locally"),
      id: String(promptId || "missing_prompt"),
      __dsm_ephemeral: true,
    });
    return normalizeState(state);
  }
  const missing = defaultCharacter();
  missing.__dsm_ephemeral = true;
  missing.id = String(characterId || "missing_character");
  missing.name = "Selected character preset is not available locally";
  missing.prompts[0].id = String(promptId || "missing_prompt");
  missing.prompts[0].name = "Select or create a local character";
  return normalizeState({ version: STATE_SCHEMA_VERSION, characters: [missing, ...state.characters] });
}

function refreshNodeFromLibrary(node, { status = "" } = {}) {
  if (!node?.__dsm) return;
  const widgets = getWidgets(node);
  const characterId = String(widgetValue(widgets.characterWidget, "") || "");
  const promptId = String(widgetValue(widgets.promptWidget, "") || "");
  const state = stateViewForSelection(characterId, promptId);
  const uiState = normalizeUiState(
    node.__dsm?.uiState || widgetValue(widgets.uiStateWidget, serializeWorkflowUiState(defaultUiState()))
  );
  cacheRenderableState(node, state, status ? { ...uiState, status } : uiState);
  restoreManagerBoxes(node);
  scheduleRender(node);
}

function refreshAllNodesFromLibrary({ syncLoaders = false, skipLoaderSyncNode = null } = {}) {
  for (const node of stateLibraryClient.nodes) {
    refreshNodeFromLibrary(node);
    if (!syncLoaders || node === skipLoaderSyncNode || !node?.__dsm) continue;
    const current = getRenderableState(node);
    const selection = ensureSelection(node, current.state);
    const character = selection.character;
    if (!character || character.__dsm_ephemeral) continue;
    syncCharacterLoaderStacksToConnectedNodes(node, character);
  }
}

function restoreNodeAndConnectedLoadersFromLibrary(node, { status = "" } = {}) {
  refreshNodeFromLibrary(node, { status });
  if (!node?.__dsm) return 0;
  const current = getRenderableState(node);
  const selection = ensureSelection(node, current.state);
  const character = selection.character;
  if (!character || character.__dsm_ephemeral) return 0;
  return syncCharacterLoaderStacksToConnectedNodes(node, character);
}

function mergeScheduledLibraryUpdate(baseCharacters, desiredCharacters, currentCharacters, { allowOverwrite = false } = {}) {
  const base = new Map((baseCharacters || []).map((character) => [character.id, character]));
  const desired = new Map((desiredCharacters || []).map((character) => [character.id, character]));
  const current = new Map((currentCharacters || []).map((character) => [character.id, character]));
  const changedIds = new Set();
  for (const id of new Set([...base.keys(), ...desired.keys()])) {
    if (canonicalJson(base.get(id)) !== canonicalJson(desired.get(id))) changedIds.add(id);
  }
  for (const id of changedIds) {
    const baseValue = base.get(id);
    const desiredValue = desired.get(id);
    const currentValue = current.get(id);
    const currentMatchesBase = canonicalJson(currentValue) === canonicalJson(baseValue);
    const currentMatchesDesired = canonicalJson(currentValue) === canonicalJson(desiredValue);
    if (!currentMatchesBase && !currentMatchesDesired && !allowOverwrite) {
      return { conflict: id, characters: currentCharacters };
    }
    if (desiredValue === undefined) current.delete(id);
    else current.set(id, structuredCloneCompat(desiredValue));
  }
  const order = [];
  for (const character of currentCharacters || []) {
    if (current.has(character.id)) order.push(current.get(character.id));
  }
  for (const character of desiredCharacters || []) {
    if (!order.some((entry) => entry.id === character.id) && current.has(character.id)) {
      order.push(current.get(character.id));
    }
  }
  return { conflict: null, characters: order };
}

function blockLibraryWrites(status) {
  stateLibraryClient.blocked = true;
  stateLibraryClient.pending = [];
  for (const node of stateLibraryClient.nodes) {
    restoreNodeAndConnectedLoadersFromLibrary(node, { status });
  }
}

async function writePendingLibrary() {
  if (stateLibraryClient.writePromise) return stateLibraryClient.writePromise;

  const run = (async () => {
    if (stateLibraryClient.blocked) return;
    stateLibraryClient.writing = true;
    try {
      while (stateLibraryClient.pending.length && !stateLibraryClient.blocked) {
        const pending = stateLibraryClient.pending.shift();
        const merged = mergeScheduledLibraryUpdate(
          pending.baseCharacters,
          pending.desiredCharacters,
          stateLibraryClient.state.characters,
          { allowOverwrite: pending.node === stateLibraryClient.lastAppliedNode },
        );
        if (merged.conflict) {
          blockLibraryWrites("Two local State Manager instances edited the same character concurrently. Reload the library; no conflicting write was sent.");
          break;
        }
        if (canonicalJson(merged.characters) === currentLibraryCanonical()) {
          stateLibraryClient.lastAppliedNode = pending.node;
          continue;
        }
        try {
          const snapshot = await stateLibraryRequest("", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              expected_revision: stateLibraryClient.revision,
              contract_version: 5,
              capabilities: ["prompt_document_v1"],
              characters: merged.characters,
            }),
          });
          installLibrarySnapshot(snapshot);
          stateLibraryClient.lastAppliedNode = pending.node;
          refreshAllNodesFromLibrary({ syncLoaders: true, skipLoaderSyncNode: pending.node });
        } catch (error) {
          if (error.status === 409) {
            blockLibraryWrites("Library changed in another tab or State Manager. Reload the library before editing again; the stale write was rejected.");
            break;
          }
          blockLibraryWrites(`Library save failed: ${error?.message || error}`);
          break;
        }
      }
    } finally {
      stateLibraryClient.writing = false;
    }
  })();

  stateLibraryClient.writePromise = run;
  try {
    return await run;
  } finally {
    if (stateLibraryClient.writePromise === run) stateLibraryClient.writePromise = null;
  }
}

function stateManagerQueueBlocked(message, code = "DSM_STATE_MANAGER_QUEUE_BLOCKED") {
  const error = new Error(message);
  error.code = code;
  return error;
}

async function flushPendingLibraryWrites() {
  while (stateLibraryClient.writePromise || stateLibraryClient.pending.length) {
    const active = stateLibraryClient.writePromise;
    if (active) await active;
    else await writePendingLibrary();
    if (stateLibraryClient.blocked) {
      throw stateManagerQueueBlocked(
        "State Manager queue blocked because a persistent library write failed. Reload the State Manager library before queueing.",
        "DSM_LIBRARY_WRITE_BLOCKED",
      );
    }
  }
  if (stateLibraryClient.blocked) {
    throw stateManagerQueueBlocked(
      "State Manager queue blocked because persistent library writes are disabled after an earlier failure. Reload the State Manager library before queueing.",
      "DSM_LIBRARY_WRITE_BLOCKED",
    );
  }
}

function validateManagedQueueTextState(promptPayload = null) {
  const graphNodes = promptPayload ? [...new Set(queuedNodeEntries(promptPayload).map(e=>e.node))] : app?.graph?._nodes || [];
  for (const managerNode of graphNodes) {
    if (!isStateManagerNode(managerNode)) continue;
    const widgets = getWidgets(managerNode);
    const { state } = getCurrentState(managerNode);
    const character = selectedCharacter(
      state,
      String(widgetValue(widgets.characterWidget, "") || ""),
    ) || state.characters?.[0];
    const prompt = selectedPrompt(
      character,
      String(widgetValue(widgets.promptWidget, "") || ""),
    ) || character?.prompts?.[0];
    if (!prompt) continue;

    const textNodes = getControlledNodes(managerNode).filter(isStateTextNode);
    for (const [index, textNode] of textNodes.entries()) {
      if (promptPayload && !queueOutputKeysForNode(promptPayload,textNode).length) continue;
      const role = getStateTextRole(textNode);
      const slot = getStateTextSlot(
        textNode,
        role,
        `${role}_${textNode?.id ?? index + 1}`,
      );
      const strict = semanticBox(textNode);
      const exact = findPromptTextBox(prompt, role, slot, { allowRoleFallback: false });
      const saved = exact || (!strict && findPromptTextBox(prompt, role, slot, { allowRoleFallback: true }));
      if (!saved && strict) throw stateManagerQueueBlocked("Missing managed semantic Text Box slot. Save or select a preset.");
      if (!saved) continue;

      const persistentText = String(saved.text ?? "");
      const localText = extractTextFromNode(textNode, role);
      if (strict ? (persistentText !== localText || textNode.__boxError ||
          canonicalJson(textNode.__semantic ?? null) !== canonicalJson(saved.semantic_document ?? null))
          : (!persistentText && localText)) {
        throw stateManagerQueueBlocked(
          `State Manager queue blocked: connected ${role}/${slot} Text Box has unsaved text or semantic changes.${persistentText ? "" : " The persistent preset is empty."} Retry saving or load the saved preset.`,
          "DSM_UNSAVED_MANAGED_TEXT",
        );
      }
    }
  }
}

async function prepareStateManagerQueuePayload(promptPayload, queueIndex, total) {
  const graph = app.graph;
  const user = stateLibraryClient.userId;
  const entries = queuedNodeEntries(promptPayload,graph);
  const semanticSources=new Set();
  for(const dest of Object.values(promptPayload.output||{}))
    for(const v of Object.values(dest.inputs||{}))
      if(Array.isArray(v)&&(v[1]===1||v[1]===2))semanticSources.add(String(v[0]));
  const strict=e=>semanticBox(e.node)||semanticSources.has(e.id)||!!e.output.inputs?.semantic_snapshot;
  const scope = new Set(entries.filter(e=>isStateTextNode(e.node)).map(e=>boxOwner(e.node)?.key).filter(Boolean));
  const selection = manager => {
    const w = getWidgets(manager);
    return [String(widgetValue(w.characterWidget, "") || ""), String(widgetValue(w.promptWidget, "") || "")];
  };
  const owners = entries.filter(e=>isStateManagerNode(e.node))
    .map(({node,id,output}) => {
      const ids = selection(node);
      const inputs = output.inputs || {};
      // The serialized graph may already be older than the live selection.
      for (const [i, key] of ["selected_character_id", "selected_prompt_id"].entries()) {
        if (typeof inputs[key] === "string" && inputs[key] !== ids[i])
          throw stateManagerQueueBlocked("Preset changed during queue preparation. Queue the current graph again.");
      }
      return {node, id, ids};
    });
  await Promise.all(entries.filter(e=>isStateTextNode(e.node)&&strict(e)).map(e=>e.node.__centerReady));
  do {
    await flushBoxes(scope);
    await flushPendingLibraryWrites();
  } while ([...scope].some(key => boxDrafts.has(key)));
  if (app.graph !== graph) throw stateManagerQueueBlocked("Workflow changed during save. Queue again.");
  if (owners.length && stateLibraryClient.userId !== user)
    throw stateManagerQueueBlocked("State Manager user changed during save. Queue again.");
  for (const {node, id, ids} of owners) {
    if (queuedNodeAt(graph,id)!==node || canonicalJson(selection(node)) !== canonicalJson(ids))
      throw stateManagerQueueBlocked("Preset changed during save. Queue the current graph again.");
  }
  for (const {node:n,id,output} of entries) {
    if (!isStateTextNode(n)) continue;
    const inputs=output.inputs;
    if (!inputs) continue;
    if (!strict({node:n,id,output})) continue;
    if(queuedNodeAt(graph,id)!==n)throw stateManagerQueueBlocked("Text Box removed during save. Queue again.");
    if (!n.__center) throw stateManagerQueueBlocked("Wait for the semantic editor to load.");
    if (n.__boxError || n.__center.invalid()) throw stateManagerQueueBlocked("Resolve Text Box errors before queueing.");
    const owner = boxOwner(n);
    const workflow = n.properties.semantic_workflow || {};
    if (Boolean(owner) !== Array.isArray(inputs.state_control) ||
        (owner && (queuedNodeAt(graph,inputs.state_control[0]) !== owner.manager ||
                   inputs.state_control[1] !== 7 ||
                   owner.role !== inputs.role || owner.slot !== (inputs.state_slot || "default"))))
      throw stateManagerQueueBlocked("Text Box connection or role changed. Queue the current graph again.");
    if (owner) {
      if (owner.key !== n.__boxKey) throw stateManagerQueueBlocked("Reload the selected prompt before queueing.");
      // The selected queued preset may differ when prompt/character wildcarding
      // is enabled. Its exact content is bound in mutateQueuedStateTextBoxes.
      inputs.semantic_snapshot = JSON.stringify({user,workflow});
    } else {
      inputs.text = extractTextFromNode(n);
      inputs.semantic_snapshot = JSON.stringify({document:n.__semantic??null,workflow,trial_policy:n.__semanticTrial||undefined});
    }
  }
  validateManagedQueueTextState(promptPayload);
  return mutatePromptForStateManagers(promptPayload, queueIndex, total);
}

function scheduleLibraryPersist(node, state) {
  const desiredCharacters = persistentCharacters(state);
  const canonical = canonicalJson(desiredCharacters);
  if (stateLibraryClient.blocked) {
    restoreNodeAndConnectedLoadersFromLibrary(node, {
      status: "This edit was not applied. Reload the State Manager library before editing again.",
    });
    return;
  }
  if (canonical === currentLibraryCanonical()) return;
  const last = stateLibraryClient.pending[stateLibraryClient.pending.length - 1];
  const scheduled = {
    node,
    baseCharacters: structuredCloneCompat(last?.node === node ? last.baseCharacters : stateLibraryClient.state.characters),
    desiredCharacters: structuredCloneCompat(desiredCharacters),
  };
  if (last?.node === node) stateLibraryClient.pending[stateLibraryClient.pending.length - 1] = scheduled;
  else stateLibraryClient.pending.push(scheduled);
  void writePendingLibrary();
}

async function reloadStateLibrary(node, { status = "Reloaded State Manager library." } = {}) {
  stateLibraryClient.blocked = false;
  stateLibraryClient.pending = [];
  stateLibraryClient.lastAppliedNode = null;
  const snapshot = await stateLibraryRequest();
  installLibrarySnapshot(snapshot, { force: true });
  refreshAllNodesFromLibrary({ syncLoaders: true });
  refreshNodeFromLibrary(node, { status });
}

async function initializeStateLibrary(
  node,
  legacyState,
  selectedCharacterId,
  selectedPromptId,
  token = null,
  { selectionAuthoritative = false } = {},
) {
  let snapshot;
  let characterId = String(selectedCharacterId || "");
  let promptId = String(selectedPromptId || "");
  let status = "";
  let migratedLegacySelection = false;
  if (legacyState && !isDefaultStateValue(legacyState)) {
    const migration = await stateLibraryRequest("/migrate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        state: legacyState,
        selected_character_id: characterId,
        selected_prompt_id: promptId,
      }),
    });
    snapshot = migration.snapshot;
    characterId = migration.selected_character_id || "";
    promptId = migration.selected_prompt_id || "";
    migratedLegacySelection = true;
    status = migration.already_migrated
      ? "Legacy embedded library was already migrated; restored its local UUID binding."
      : "Migrated the legacy embedded State Manager library into persistent user storage.";
  } else {
    snapshot = await stateLibraryRequest();
  }
  if (token != null && node.__dsmLibraryLoadToken !== token) return false;
  installLibrarySnapshot(snapshot);
  const widgets = getWidgets(node);
  setWidgetValue(widgets.stateWidget, serializeBinding());
  setWidgetValue(widgets.characterWidget, characterId || "default_character");
  setWidgetValue(widgets.promptWidget, promptId || "default_prompt");

  // A library fetch is not a selection event. In particular, constructor-time
  // widget defaults are not evidence that the user selected the built-in
  // default. Only a selection that came from workflow/browser persistence, or
  // a legacy migration whose UUIDs were remapped, is allowed to become the
  // authoritative startup selection.
  if (selectionAuthoritative || migratedLegacySelection) {
    rememberAuthoritativeSelection(
      node,
      widgetValue(widgets.characterWidget, ""),
      widgetValue(widgets.promptWidget, ""),
      { persist: migratedLegacySelection },
    );
  }

  const state = stateViewForSelection(
    widgetValue(widgets.characterWidget, ""),
    widgetValue(widgets.promptWidget, ""),
  );
  const uiState = normalizeUiState(widgetValue(widgets.uiStateWidget, serializeUiState(defaultUiState())));
  setWidgetValue(widgets.uiStateWidget, serializeWorkflowUiState(uiState));
  refreshAllNodesFromLibrary();
  cacheRenderableState(node, state, status ? { ...uiState, status } : uiState);
  restoreManagerBoxes(node);
  scheduleRender(node);
  return true;
}

function selectionIdsForState(state, characterId = "", promptId = "") {
  const normalizedState = normalizeState(state);
  const character = normalizedState.characters.find((item) => item.id === characterId) || normalizedState.characters[0];
  const prompt = character?.prompts?.find((item) => item.id === promptId) || character?.prompts?.[0];
  return { characterId: character?.id || "", promptId: prompt?.id || "" };
}

function downloadJsonFile(filename, payload) {
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    anchor.rel = "noopener";
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
  } finally {
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }
}

async function exportCharacterJson(characterId) {
  const payload = await stateLibraryRequest(`/characters/${encodeURIComponent(characterId)}/export`);
  downloadJsonFile(`dora-state-manager-character-${characterId}.json`, payload);
}

async function exportLibraryJson() {
  const payload = await stateLibraryRequest("/export");
  downloadJsonFile("dora-state-manager-library.json", payload);
}

async function importStateJsonFile(node, file) {
  if (!file) return;
  const text = await file.text();
  const parsed = JSON.parse(String(text || ""));
  const result = await stateLibraryRequest("/import", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(parsed),
  });
  installLibrarySnapshot(result.snapshot);
  refreshAllNodesFromLibrary({ syncLoaders: true });
  const characterId = result.character?.id || result.character_ids?.[0] || "";
  if (characterId) {
    const character = stateLibraryClient.state.characters.find((item) => item.id === characterId);
    const widgets = getWidgets(node);
    setWidgetValue(widgets.characterWidget, characterId);
    setWidgetValue(widgets.promptWidget, character?.prompts?.[0]?.id || "");
  }
  restoreNodeAndConnectedLoadersFromLibrary(node, { status: `Imported ${file.name || "State Manager JSON"}.` });
}

function getWidgets(node) {
  const map = new Map();
  for (const widget of node.widgets ?? []) map.set(widget.name, widget);
  return {
    stateWidget: map.get(STATE_WIDGET),
    uiStateWidget: map.get(UI_STATE_WIDGET),
    characterWidget: map.get(SELECTED_CHARACTER_WIDGET),
    promptWidget: map.get(SELECTED_PROMPT_WIDGET),
  };
}

function normalizeSelectionIdentity(characterId = "", promptId = "") {
  return {
    characterId: String(characterId || "").trim(),
    promptId: String(promptId || "").trim(),
  };
}

function readSelectionMirror(node, serializedNode = null) {
  const raw = serializedNode?.properties?.[SELECTION_MIRROR_PROPERTY]
    ?? node?.properties?.[SELECTION_MIRROR_PROPERTY];
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
  const selection = normalizeSelectionIdentity(raw.character_id, raw.prompt_id);
  if (!selection.characterId && !selection.promptId) return null;
  return selection;
}

function distributionSafeSelectionEnabled(node, serializedNode = null) {
  const serializedValue = serializedNode?.properties?.[DISTRIBUTION_SAFE_PROPERTY];
  if (serializedValue === true || serializedValue === false) return serializedValue;
  return node?.properties?.[DISTRIBUTION_SAFE_PROPERTY] === true;
}

function ensureLocalSelectionBinding(node) {
  if (!node) return "";
  node.properties = node.properties || {};
  let binding = String(node.properties[LOCAL_SELECTION_BINDING_PROPERTY] || "").trim();
  if (!binding) {
    binding = makeId("local_selection");
    node.properties[LOCAL_SELECTION_BINDING_PROPERTY] = binding;
  }
  return binding;
}

function localSelectionStorageKeys(node, serializedNode = null, { create = false } = {}) {
  const serializedBinding = String(
    serializedNode?.properties?.[LOCAL_SELECTION_BINDING_PROPERTY] || "",
  ).trim();
  const binding = serializedBinding || String(
    node?.properties?.[LOCAL_SELECTION_BINDING_PROPERTY] || "",
  ).trim() || (create ? ensureLocalSelectionBinding(node) : "");
  if (!binding) return [];
  const base = `${LOCAL_SELECTION_STORAGE_PREFIX}:${binding}`;
  const nodeId = String(serializedNode?.id ?? node?.id ?? "").trim();
  return nodeId ? [`${base}:${nodeId}`, base] : [base];
}

function readLocalSelection(node, serializedNode = null) {
  const storage = globalThis.localStorage;
  if (!storage || typeof storage.getItem !== "function") return null;
  try {
    for (const key of localSelectionStorageKeys(node, serializedNode)) {
      const raw = storage.getItem(key);
      if (!raw) continue;
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) continue;
      const selection = normalizeSelectionIdentity(parsed.character_id, parsed.prompt_id);
      if (selection.characterId || selection.promptId) return selection;
    }
    return null;
  } catch {
    return null;
  }
}

function writeLocalSelection(node, characterId, promptId) {
  if (!node) return false;
  const storage = globalThis.localStorage;
  if (!storage || typeof storage.setItem !== "function") return false;
  const keys = localSelectionStorageKeys(node, null, { create: true });
  if (!keys.length) return false;
  const selection = normalizeSelectionIdentity(characterId, promptId);
  const payload = JSON.stringify({
    version: 1,
    character_id: selection.characterId || "default_character",
    prompt_id: selection.promptId || "default_prompt",
  });
  try {
    storage.setItem(keys[0], payload);
    // If selection was written before ComfyUI assigned a stable node id, the
    // binding-only key remains a valid fallback. Once an id is available, keep
    // the exact key authoritative and retire that construction-time fallback.
    if (keys.length > 1 && typeof storage.removeItem === "function") {
      storage.removeItem(keys[1]);
    }
    return true;
  } catch {
    return false;
  }
}

function writeSelectionMirror(node, characterId, promptId) {
  if (!node) return;
  const selection = normalizeSelectionIdentity(characterId, promptId);
  node.properties = node.properties || {};
  if (distributionSafeSelectionEnabled(node)) {
    writeLocalSelection(node, selection.characterId, selection.promptId);
    delete node.properties[SELECTION_MIRROR_PROPERTY];
    return;
  }
  node.properties[SELECTION_MIRROR_PROPERTY] = {
    version: 1,
    character_id: selection.characterId || "default_character",
    prompt_id: selection.promptId || "default_prompt",
  };
}

function configuredSelectionIdentity(node, serializedNode = null) {
  if (!serializedNode) return null;

  const widgets = getWidgets(node);
  const named = serializedNode.widgets_values_named;
  const namedHasSelection = Boolean(
    named
    && typeof named === "object"
    && (
      Object.prototype.hasOwnProperty.call(named, SELECTED_CHARACTER_WIDGET)
      || Object.prototype.hasOwnProperty.call(named, SELECTED_PROMPT_WIDGET)
    )
  );

  const values = serializedNode.widgets_values;
  const characterIndex = (node?.widgets || []).indexOf(widgets.characterWidget);
  const promptIndex = (node?.widgets || []).indexOf(widgets.promptWidget);
  const positionalHasSelection = Boolean(
    Array.isArray(values)
    && (
      (characterIndex >= 0 && characterIndex < values.length)
      || (promptIndex >= 0 && promptIndex < values.length)
    )
  );

  if (!namedHasSelection && !positionalHasSelection) return null;

  // LGraphNode.configure() restores widget values before invoking onConfigure().
  // The live widgets therefore already embody the frontend's actual restoration
  // policy: positional values by default, or named values when that experimental
  // setting is enabled. Do not independently prefer widgets_values_named here;
  // the two serialized shadows can legitimately disagree, and doing so would
  // override the value ComfyUI itself just restored.
  return normalizeSelectionIdentity(
    widgetValue(widgets.characterWidget, ""),
    widgetValue(widgets.promptWidget, ""),
  );
}

function selectionResolutionForLibraryLoad(node, serializedNode = null) {
  const configured = configuredSelectionIdentity(node, serializedNode);
  if (distributionSafeSelectionEnabled(node, serializedNode)) {
    // Distribution-safe workflow JSON deliberately carries default IDs. Restore
    // this browser's private selection from local storage. A default pair in the
    // workflow is a redaction placeholder, not evidence that the browser chose
    // the built-in default.
    const local = readLocalSelection(node, serializedNode);
    if (local) return { ...local, source: "local", authoritative: true };

    // PR #82 briefly shipped a workflow-property mirror before the browser-local
    // binding existed. Accept a non-default mirror once as a migration source.
    const legacyMirror = readSelectionMirror(node, serializedNode);
    if (
      legacyMirror
      && !selectionIsDefault(legacyMirror.characterId, legacyMirror.promptId)
    ) {
      return { ...legacyMirror, source: "legacy_mirror", authoritative: true };
    }

    if (
      configured
      && !selectionIsDefault(configured.characterId, configured.promptId)
    ) {
      return { ...configured, source: "configured", authoritative: true };
    }
    if (configured) {
      return { ...configured, source: "distribution_safe_placeholder", authoritative: false };
    }
  } else {
    const mirror = readSelectionMirror(node, serializedNode);
    // A non-default configured selection is unambiguous. A default configured
    // selection paired with a non-default mirror is the signature left by the
    // old startup/serialization race. A genuine explicit default selection has
    // a default mirror too, so the configured default remains authoritative.
    if (
      configured
      && !selectionIsDefault(configured.characterId, configured.promptId)
    ) {
      return { ...configured, source: "configured", authoritative: true };
    }
    if (mirror && !selectionIsDefault(mirror.characterId, mirror.promptId)) {
      return { ...mirror, source: "mirror", authoritative: true };
    }
    if (configured) return { ...configured, source: "configured", authoritative: true };
    if (mirror) return { ...mirror, source: "mirror", authoritative: true };
  }

  const widgets = getWidgets(node);
  return {
    ...normalizeSelectionIdentity(
      widgetValue(widgets.characterWidget, ""),
      widgetValue(widgets.promptWidget, ""),
    ),
    source: "live_fallback",
    authoritative: false,
  };
}

function selectionIdentityForLibraryLoad(node, serializedNode = null) {
  const resolution = selectionResolutionForLibraryLoad(node, serializedNode);
  return normalizeSelectionIdentity(resolution.characterId, resolution.promptId);
}

function authoritativeSelectionIdentity(node) {
  const value = node?.__dsmAuthoritativeSelection;
  if (!value || typeof value !== "object") return null;
  const selection = normalizeSelectionIdentity(value.characterId, value.promptId);
  if (!selection.characterId && !selection.promptId) return null;
  return selection;
}

function rememberAuthoritativeSelection(node, characterId, promptId, { persist = false } = {}) {
  if (!node) return normalizeSelectionIdentity(characterId, promptId);
  const selection = normalizeSelectionIdentity(characterId, promptId);
  node.__dsmAuthoritativeSelection = selection;
  if (persist) writeSelectionMirror(node, selection.characterId, selection.promptId);
  return selection;
}

function applySelectionIdentity(node, selection) {
  const widgets = getWidgets(node);
  const normalized = normalizeSelectionIdentity(selection?.characterId, selection?.promptId);
  setWidgetValue(widgets.characterWidget, normalized.characterId || "default_character");
  setWidgetValue(widgets.promptWidget, normalized.promptId || "default_prompt");
  return normalized;
}

function setWidgetValue(widget, value) {
  if (!widget) return;
  widget.value = value;
  widget.callback?.(value);
}

function widgetValue(widget, fallback = "") {
  return widget?.value ?? fallback;
}

function hideWidget(widget) {
  if (!widget || widget.__dsmHidden) return;
  widget.__dsmHidden = true;
  widget.hidden = true;
  widget.options = widget.options || {};
  widget.options.hidden = true;
  widget.type = "hidden";
  widget.computeSize = () => [0, 0];
  widget.draw = () => {};
}

function getCurrentState(node) {
  if (node?.__dsm?.state && node?.__dsm?.uiState) {
    return { state: node.__dsm.state, uiState: node.__dsm.uiState };
  }
  const widgets = getWidgets(node);
  const state = stateViewForSelection(
    String(widgetValue(widgets.characterWidget, "") || ""),
    String(widgetValue(widgets.promptWidget, "") || ""),
  );
  const uiState = normalizeUiState(widgetValue(widgets.uiStateWidget, serializeUiState(defaultUiState())));
  return { state, uiState };
}

function selectedCharacter(state, selectedId) {
  return state.characters.find((c) => c.id === selectedId) || state.characters[0];
}

function selectedPrompt(character, selectedId) {
  return character.prompts.find((p) => p.id === selectedId) || character.prompts[0];
}

function ensureSelection(node, state) {
  const { characterWidget, promptWidget } = getWidgets(node);
  let charId = String(widgetValue(characterWidget, "") || "").trim();
  let character = selectedCharacter(state, charId);
  if (!character || character.id !== charId) {
    character = state.characters[0];
    charId = character.id;
    setWidgetValue(characterWidget, charId);
  }
  let promptId = String(widgetValue(promptWidget, "") || "").trim();
  let prompt = selectedPrompt(character, promptId);
  if (!prompt || prompt.id !== promptId) {
    prompt = character.prompts[0];
    setWidgetValue(promptWidget, prompt.id);
  }
  return { character, prompt };
}

function stateManagerWorkflowPersistenceSignature(node) {
  const widgets = getWidgets(node);
  const distributionSafe = distributionSafeSelectionEnabled(node);
  const selection = normalizeSelectionIdentity(
    widgetValue(widgets.characterWidget, ""),
    widgetValue(widgets.promptWidget, ""),
  );
  const properties = node?.properties || {};
  const mirror = distributionSafe ? null : readSelectionMirror(node);
  return canonicalJson({
    ui_state_json: serializeWorkflowUiState(
      widgetValue(widgets.uiStateWidget, serializeWorkflowUiState(defaultUiState())),
    ),
    selected_character_id: distributionSafe
      ? "default_character"
      : (selection.characterId || "default_character"),
    selected_prompt_id: distributionSafe
      ? "default_prompt"
      : (selection.promptId || "default_prompt"),
    selection_mirror: mirror
      ? {
          character_id: mirror.characterId || "default_character",
          prompt_id: mirror.promptId || "default_prompt",
        }
      : null,
    local_selection_binding: distributionSafe
      ? String(properties[LOCAL_SELECTION_BINDING_PROPERTY] || "")
      : "",
  });
}

function captureStateManagerWorkflowState() {
  const canvas = app?.canvas;
  if (
    typeof canvas?.emitBeforeChange !== "function"
    || typeof canvas?.emitAfterChange !== "function"
  ) {
    return false;
  }

  // State Manager controls are DOM widgets. ComfyUI's global mouseup capture
  // runs before a DOM click handler, so a workflow-relevant mutation can land
  // after the frontend's normal snapshot. Emit a completed change transaction
  // only when State Manager's serialized workflow contract actually changed.
  canvas.emitBeforeChange();
  canvas.emitAfterChange();
  return true;
}

function markNodeDirty(node, { captureWorkflow = false } = {}) {
  node?.setDirtyCanvas?.(true, true);
  node?.graph?.change?.();
  if (captureWorkflow) captureStateManagerWorkflowState();
}

function markDownstreamDirty(node) {
  const graph = getGraph(node);
  if (!graph || !node) return 0;
  const queue = [node];
  const seen = new Set([node.id]);
  let changed = 0;
  while (queue.length) {
    const current = queue.shift();
    for (const output of current?.outputs || []) {
      for (const linkId of output?.links || []) {
        const link = graph.links?.[linkId];
        if (!link) continue;
        const target = graph.getNodeById?.(link.target_id);
        if (!target || seen.has(target.id)) continue;
        seen.add(target.id);
        markNodeDirty(target);
        changed += 1;
        queue.push(target);
      }
    }
  }
  return changed;
}

function updateState(node, state, uiState, opts = {}) {
  const widgets = getWidgets(node);
  const workflowPersistenceBefore = stateManagerWorkflowPersistenceSignature(node);
  const currentCharacterId = opts.characterId ?? String(widgetValue(widgets.characterWidget, "") || "");
  const currentPromptId = opts.promptId ?? String(widgetValue(widgets.promptWidget, "") || "");
  const materialized = materializeEditedDefault(state, currentCharacterId, currentPromptId);
  const normalizedState = materialized.state;
  const normalizedUiState = stripBackupRestoreStatus(uiState || defaultUiState());
  const nextUiState = normalizeUiState({
    ...normalizedUiState,
    status: opts.status ?? normalizedUiState.status,
  });
  setWidgetValue(widgets.characterWidget, materialized.characterId || "default_character");
  setWidgetValue(widgets.promptWidget, materialized.promptId || "default_prompt");
  const { character, prompt } = ensureSelection(node, normalizedState);
  setWidgetValue(widgets.stateWidget, serializeBinding());
  setWidgetValue(widgets.uiStateWidget, serializeWorkflowUiState(nextUiState));
  setWidgetValue(widgets.characterWidget, materialized.characterId || character.id);
  setWidgetValue(widgets.promptWidget, materialized.promptId || prompt.id);
  rememberAuthoritativeSelection(
    node,
    widgetValue(widgets.characterWidget, ""),
    widgetValue(widgets.promptWidget, ""),
    { persist: true },
  );
  node.properties = node.properties || {};
  delete node.properties.dora_state_manager;
  delete node.properties.dora_state_manager_backup_node_uid;
  cacheRenderableState(node, normalizedState, nextUiState);
  restoreManagerBoxes(node);
  if (opts.renameLoaderSlotFrom != null) {
    renameConnectedLoaderSlot(
      node,
      character,
      opts.renameLoaderSlotFrom,
      opts.syncLoaderSlot ?? opts.renameLoaderSlotFrom
    );
  } else if (opts.syncLoaders === true) {
    syncCharacterLoaderStacksToConnectedNodes(node, character);
  } else if (opts.syncLoaderSlot != null) {
    syncCharacterLoaderStacksToConnectedNodes(node, character, opts.syncLoaderSlot);
  }
  if (opts.persist !== false) scheduleLibraryPersist(node, normalizedState);
  const workflowPersistenceChanged = workflowPersistenceBefore
    !== stateManagerWorkflowPersistenceSignature(node);
  if (opts.dirty !== false) {
    markNodeDirty(node, { captureWorkflow: workflowPersistenceChanged });
  }
  if (opts.render !== false) scheduleRender(node);
}

function cacheRenderableState(node, state, uiState) {
  const ctx = node.__dsm;
  if (!ctx) return;
  ctx.state = normalizeState(state);
  ctx.uiState = normalizeUiState(uiState);
}

function getRenderableState(node) {
  const ctx = node.__dsm;
  if (ctx?.state && ctx?.uiState) return { state: ctx.state, uiState: ctx.uiState };
  const snapshot = getCurrentState(node);
  cacheRenderableState(node, snapshot.state, snapshot.uiState);
  return snapshot;
}

function setStatus(node, text) {
  const { state, uiState } = getCurrentState(node);
  updateState(node, state, { ...uiState, status: String(text ?? "") });
}

function getFiniteNumber(value, fallback = 0) {
  const number = Number(value);
  return Number.isFinite(number) ? number : fallback;
}

function getWidgetOuterHeight(node, widget) {
  const nodeHeight = Math.max(MIN_NODE_HEIGHT, getFiniteNumber(node?.size?.[1], MIN_NODE_HEIGHT));
  const widgetY = Math.max(0, getFiniteNumber(widget?.y, getFiniteNumber(widget?.last_y, 0)));
  return Math.max(MIN_WIDGET_HEIGHT, nodeHeight - widgetY - 16);
}

function syncDomWidgetSize(node, widget) {
  const ctx = node.__dsm;
  if (!ctx?.root) return;
  const margin = Math.max(0, getFiniteNumber(widget.margin, 10));
  const outerHeight = getWidgetOuterHeight(node, widget);
  const innerHeight = Math.max(0, outerHeight - margin * 2);
  const width = Math.max(MIN_NODE_WIDTH, getFiniteNumber(node?.size?.[0], MIN_NODE_WIDTH));
  ctx.root.style.width = `${Math.max(0, width - margin * 2)}px`;
  ctx.root.style.height = `${innerHeight}px`;
}

function scheduleRender(node) {
  const ctx = node.__dsm;
  if (!ctx || ctx.renderFrame) return;
  ctx.renderFrame = requestAnimationFrame(() => {
    ctx.renderFrame = 0;
    renderNode(node);
  });
}

function schedulePostLoadLoaderSync(node) {
  const ctx = node?.__dsm;
  if (!ctx) return false;
  if (ctx.postLoadSyncFrame) cancelAnimationFrame(ctx.postLoadSyncFrame);
  ctx.postLoadSyncFrame = requestAnimationFrame(() => {
    ctx.postLoadSyncFrame = 0;
    if (!stateLibraryClient.nodes.has(node)) return;
    synchronizeConnectedLoadersAfterLibraryLoad(node);
  });
  return true;
}

function chainNodeCallback(node, name, fn) {
  const original = node[name];
  node[name] = function (...args) {
    const result = original?.apply(this, args);
    fn.apply(this, args);
    return result;
  };
}

function isNodeDefForClass(nodeData, nodeType, classNames) {
  const values = [nodeData?.name, nodeData?.display_name, nodeType?.comfyClass, nodeType?.title]
    .map((value) => String(value ?? ""));
  return classNames.some((className) => values.includes(className));
}

function isTargetNode(nodeData, nodeType) {
  return isNodeDefForClass(nodeData, nodeType, [NODE_CLASS, LEGACY_NODE_CLASS]);
}

function isStateTextNodeDef(nodeData, nodeType) {
  return isNodeDefForClass(nodeData, nodeType, [STATE_TEXT_CLASS, STATE_TEXT_DISPLAY_CLASS]);
}

function isStateSeedNodeDef(nodeData, nodeType) {
  return isNodeDefForClass(nodeData, nodeType, [STATE_SEED_CLASS, STATE_SEED_DISPLAY_CLASS]);
}

function nodeNameText(node) {
  return [node?.comfyClass, node?.type, node?.title, node?.constructor?.title].map((v) => String(v ?? "")).join(" ");
}

function isDoraLoaderNode(node) {
  return nodeNameText(node).includes(DORA_LOADER_CLASS);
}

function hasExactNodeClass(node, className) {
  return [node?.comfyClass, node?.type, node?.constructor?.title]
    .map((value) => String(value ?? ""))
    .some((value) => value === className);
}

function hasAnyNodeClassOrTitle(node, classNames) {
  const values = [node?.comfyClass, node?.type, node?.title, node?.constructor?.title].map((value) => String(value ?? ""));
  return classNames.some((className) => values.includes(className));
}

function isStateManagerNode(node) {
  return hasExactNodeClass(node, NODE_CLASS) || hasExactNodeClass(node, LEGACY_NODE_CLASS);
}

function isStateTextNode(node) {
  return hasAnyNodeClassOrTitle(node, [STATE_TEXT_CLASS, STATE_TEXT_DISPLAY_CLASS]);
}

function isStateSeedNode(node) {
  return hasAnyNodeClassOrTitle(node, [STATE_SEED_CLASS, STATE_SEED_DISPLAY_CLASS]);
}

function getRoleWidget(node) {
  const map = getWidgetMap(node);
  return map.get("role") || null;
}

function getStateTextSlotWidget(node) {
  const map = getWidgetMap(node);
  return map.get(STATE_TEXT_SLOT_WIDGET) || map.get("slot") || null;
}

function getStateTextRole(node, fallback = "generic") {
  return normalizeTextRole(getRoleWidget(node)?.value, fallback);
}

function getStateTextSlot(node, role = "generic", fallback = "default") {
  const widgetValue = getStateTextSlotWidget(node)?.value;
  const propValue = node?.properties?.dora_state_text_slot;
  const normalizedRole = normalizeTextRole(role, "generic");
  return normalizeTextSlot(widgetValue ?? propValue, normalizedRole === "generic" ? fallback : "default");
}

function setStateTextSlot(node, slot) {
  const normalized = normalizeTextSlot(slot, "default");
  const widget = getStateTextSlotWidget(node);
  if (widget) setNodeWidget(node, widget, normalized);
  node.properties = node.properties || {};
  node.properties.dora_state_text_slot = normalized;
  return normalized;
}

function stateTextLabel(node, role, slot) {
  const title = String(node?.title || "").trim();
  if (title && title !== STATE_TEXT_CLASS && title !== STATE_TEXT_DISPLAY_CLASS) return title;
  return `${normalizeTextRole(role, "generic")} ${normalizeTextSlot(slot, "default")}`;
}

function ensureUniqueStateTextSlot(node, role, usedKeys, fallbackIndex = 0) {
  let slot = getStateTextSlot(node, role, `${normalizeTextRole(role, "generic")}_${node?.id ?? fallbackIndex + 1}`);
  const baseFallback = `${normalizeTextRole(role, "generic")}_${node?.id ?? fallbackIndex + 1}`;
  const original = slot;
  let key = textBoxKey(role, slot);
  if (!slot || usedKeys.has(key)) {
    slot = normalizeTextSlot(baseFallback, `text_${fallbackIndex + 1}`);
    key = textBoxKey(role, slot);
  }
  let suffix = 2;
  const base = slot;
  while (usedKeys.has(key)) {
    slot = `${base}_${suffix++}`;
    key = textBoxKey(role, slot);
  }
  usedKeys.add(key);
  if (slot !== original) setStateTextSlot(node, slot);
  return slot;
}

function getControlledTargets(node) {
  return getOutputTargets(node, OUTPUT_NAMES.control);
}

function getControlledNodes(node) {
  return uniqueNodes(getControlledTargets(node));
}

function getDoraLoaderSlot(sourceNode, fallbackIndex = 0) {
  const loaderApi = globalThis.__doraPowerLoraLoaderApi;
  if (loaderApi?.getSlot && isDoraLoaderNode(sourceNode)) {
    return normalizeLoaderSlot(loaderApi.getSlot(sourceNode), `loader_${sourceNode?.id ?? fallbackIndex + 1}`);
  }
  const widgetMap = getWidgetMap(sourceNode);
  const widgetValue = widgetMap.get("state_slot")?.value;
  const propValue = sourceNode?.properties?.dora_state_slot;
  return normalizeLoaderSlot(widgetValue ?? propValue, `loader_${sourceNode?.id ?? fallbackIndex + 1}`);
}

function getDoraLoaderLabel(sourceNode, slot) {
  const title = String(sourceNode?.title || "").trim();
  if (title && title !== DORA_LOADER_CLASS) return title;
  return slot || "loader";
}

function normalizeDoraLoaderState(state, sourceNode = null, fallbackIndex = 0) {
  const st = state && typeof state === "object" ? state : {};
  const rowsIn = Array.isArray(st.rows) ? st.rows : Array.isArray(st.loras) ? st.loras : [];
  const rows = rowsIn.map(normalizeLoraRow).filter((row) => row.name && row.name !== "None");
  const slot = normalizeLoaderSlot(st.slot ?? (sourceNode ? getDoraLoaderSlot(sourceNode, fallbackIndex) : "default"), `loader_${sourceNode?.id ?? fallbackIndex + 1}`);
  return {
    slot,
    label: String(st.label ?? getDoraLoaderLabel(sourceNode, slot)).trim() || slot,
    loras: rows,
    loader_globals: normalizeLoaderGlobals(st.globals ?? st.loader_globals),
  };
}

function extractLoraStackFromNode(sourceNode, fallbackIndex = 0) {
  if (!sourceNode) return null;
  const loaderApi = globalThis.__doraPowerLoraLoaderApi;
  if (loaderApi?.getState && isDoraLoaderNode(sourceNode)) return normalizeDoraLoaderState(loaderApi.getState(sourceNode), sourceNode, fallbackIndex);
  if (sourceNode.properties?.dora_power_lora) return normalizeDoraLoaderState(sourceNode.properties.dora_power_lora, sourceNode, fallbackIndex);
  if (sourceNode._doraRows || sourceNode._doraGlobals) {
    return normalizeDoraLoaderState({ rows: sourceNode._doraRows || [], globals: sourceNode._doraGlobals || {} }, sourceNode, fallbackIndex);
  }
  return null;
}

function applyLoraStackToNode(targetNode, character) {
  if (!targetNode || !isDoraLoaderNode(targetNode)) return false;
  const slot = getDoraLoaderSlot(targetNode);
  let stack = findCharacterLoaderStack(character, slot, { allowFallback: false });
  if (!stack) {
    const stacks = getCharacterLoaderStacks(character);
    const legacyDefault = stacks.length === 1 && normalizeLoaderSlot(stacks[0]?.slot, "default") === "default";
    if (!legacyDefault) return false;
    stack = stacks[0];
  }
  if (!stack) return false;
  const payload = {
    slot,
    label: stack.label,
    loras: stack.loras || [],
    loader_globals: stack.loader_globals || {},
  };
  const loaderApi = globalThis.__doraPowerLoraLoaderApi;
  if (loaderApi?.setState) {
    return !!loaderApi.setState(targetNode, payload, { notifyStateManager: false });
  }

  const rows = (payload.loras || []).map((row) => ({
    enabled: !!row.enabled,
    name: row.name || "None",
    strengthModel: normalizeNumber(row.strength_model, 1.0),
    strengthClip: normalizeNumber(row.strength_clip, normalizeNumber(row.strength_model, 1.0)),
  }));
  targetNode.properties = targetNode.properties || {};
  targetNode.properties.dora_state_slot = slot;
  targetNode.properties.dora_power_lora = { rows, globals: normalizeLoaderGlobals(payload.loader_globals) };
  targetNode._doraRows = rows;
  targetNode._doraGlobals = normalizeLoaderGlobals(payload.loader_globals);
  markNodeDirty(targetNode);
  return true;
}


function getSelectedGraphNodes() {
  const selected = app?.canvas?.selected_nodes;
  if (Array.isArray(selected)) return selected;
  if (selected && typeof selected === "object") return Object.values(selected).filter(Boolean);
  return [];
}

function getGraph(node) {
  return node?.graph || app.graph;
}

function getOutputTargets(node, outputNames) {
  const names = new Set(outputNames);
  const graph = getGraph(node);
  const out = [];
  for (const output of node.outputs || []) {
    if (!names.has(output.name)) continue;
    for (const linkId of output.links || []) {
      const link = graph?.getLink?.(linkId) ?? graph?.links?.get?.(linkId) ?? graph?.links?.[linkId];
      if (!link) continue;
      const targetNode = graph?.getNodeById?.(link.target_id);
      if (!targetNode) continue;
      const input = (targetNode.inputs || [])[link.target_slot] || null;
      out.push({ node: targetNode, link, outputName: output.name, inputName: input?.name || "" });
    }
  }
  return out;
}

function uniqueNodes(targets) {
  const seen = new Set();
  const out = [];
  for (const target of targets) {
    const node = target?.node || target;
    if (!node || seen.has(node.id)) continue;
    seen.add(node.id);
    out.push(node);
  }
  return out;
}

function getManagedLoaderNodes(managerNode) {
  const controlled = getControlledNodes(managerNode).filter(isDoraLoaderNode);
  if (controlled.length) return controlled;
  return uniqueNodes(getOutputTargets(managerNode, OUTPUT_NAMES.lora)).filter(isDoraLoaderNode);
}

function pickPrimarySettingsLoaderStack(managerNode, character) {
  const stacks = getCharacterLoaderStacks(character);
  for (const loader of getManagedLoaderNodes(managerNode)) {
    const slot = normalizeLoaderSlot(getDoraLoaderSlot(loader), "default");
    const matching = stacks.find(
      (stack) => normalizeLoaderSlot(stack?.slot, "default") === slot
    );
    if (matching) return matching;
  }
  return stacks.find((stack) => normalizeLoaderSlot(stack?.slot, "default") === "default")
    || stacks[0]
    || defaultLoaderStack();
}

function syncCharacterLoaderStacksToConnectedNodes(managerNode, character, slot = null) {
  const wanted = slot == null ? null : normalizeLoaderSlot(slot, "default");
  let changed = 0;
  for (const loader of getManagedLoaderNodes(managerNode)) {
    if (wanted != null && normalizeLoaderSlot(getDoraLoaderSlot(loader), "default") !== wanted) continue;
    if (applyLoraStackToNode(loader, character)) changed += 1;
  }
  return changed;
}

function renameConnectedLoaderSlot(managerNode, character, fromSlot, toSlot) {
  const from = normalizeLoaderSlot(fromSlot, "default");
  const to = normalizeLoaderSlot(toSlot, from);
  const loaderApi = globalThis.__doraPowerLoraLoaderApi;
  let changed = 0;
  for (const loader of getManagedLoaderNodes(managerNode)) {
    if (normalizeLoaderSlot(getDoraLoaderSlot(loader), "default") !== from) continue;
    if (loaderApi?.setSlot) {
      loaderApi.setSlot(loader, to, { notifyStateManager: false });
    } else {
      loader.properties = loader.properties || {};
      loader.properties.dora_state_slot = to;
    }
    if (applyLoraStackToNode(loader, character)) changed += 1;
  }
  return changed;
}

function syncConnectedLoaderStateIntoManager(
  managerNode,
  onlyLoader = null,
  { persist = true, status = "", render = true, dirty = true, previousSlot = null } = {}
) {
  if (!managerNode) return 0;
  const loaders = getManagedLoaderNodes(managerNode);
  const current = getRenderableState(managerNode);
  const selection = ensureSelection(managerNode, current.state);
  let changed = 0;

  let syncStatus = status;
  for (const [index, loader] of loaders.entries()) {
    if (onlyLoader && loader !== onlyLoader) continue;
    const stack = extractLoraStackFromNode(loader, index);
    if (!stack) continue;
    let incomingNormalized = normalizeLoaderStack(stack, index);

    const oldSlot = onlyLoader && previousSlot != null
      ? normalizeLoaderSlot(previousSlot, "")
      : "";
    const newSlot = normalizeLoaderSlot(incomingNormalized.slot, "default");
    if (oldSlot && oldSlot !== newSlot) {
      const stacks = getCharacterLoaderStacks(selection.character);
      const oldIndex = stacks.findIndex(
        (item) => normalizeLoaderSlot(item?.slot, "default") === oldSlot
      );
      const targetIndex = stacks.findIndex(
        (item) => normalizeLoaderSlot(item?.slot, "default") === newSlot
      );

      if (oldIndex >= 0 && targetIndex >= 0 && targetIndex !== oldIndex) {
        // A loader slot is an identity key. Never silently overwrite a different
        // saved stack when the user renames a connected loader onto an occupied slot.
        const loaderApi = globalThis.__doraPowerLoraLoaderApi;
        loaderApi?.setSlot?.(loader, oldSlot, { notifyStateManager: false });
        incomingNormalized = {
          ...incomingNormalized,
          slot: oldSlot,
          label: stacks[oldIndex]?.label || incomingNormalized.label || oldSlot,
        };
        syncStatus = `State slot "${newSlot}" already exists in this preset; kept connected loader on "${oldSlot}".`;
      } else if (oldIndex >= 0) {
        // Preserve stack identity across a loader-side slot rename instead of
        // appending a second stack and leaving the old slot stale.
        stacks[oldIndex] = incomingNormalized;
        syncLegacyLoaderMirror(selection.character);
        changed += 1;
        continue;
      }
    }

    const existing = findCharacterLoaderStack(selection.character, incomingNormalized.slot, { allowFallback: false });
    const existingNormalized = existing ? normalizeLoaderStack(existing, index) : null;
    if (existingNormalized && canonicalJson(existingNormalized) === canonicalJson(incomingNormalized)) continue;

    if (!existing && normalizeLoaderSlot(incomingNormalized.slot, "default") !== "default") {
      const stacks = getCharacterLoaderStacks(selection.character);
      const soleDefault = stacks.length === 1
        && normalizeLoaderSlot(stacks[0]?.slot, "default") === "default"
        && !loaderStackHasMeaningfulState(stacks[0]);
      if (soleDefault) {
        stacks[0] = incomingNormalized;
        syncLegacyLoaderMirror(selection.character);
        changed += 1;
        continue;
      }
    }

    setCharacterLoaderStack(selection.character, incomingNormalized);
    changed += 1;
  }

  if (changed) {
    updateState(managerNode, current.state, current.uiState, {
      characterId: selection.character.id,
      promptId: selection.prompt.id,
      persist,
      render,
      dirty,
      status: syncStatus || `Synced ${changed} connected DoRA loader${changed === 1 ? "" : "s"} into this preset.`,
    });
  }
  return changed;
}

function loaderStackHasMeaningfulState(stack) {
  const normalized = normalizeLoaderStack(stack || {});
  if ((normalized.loras || []).some((row) => row?.name && row.name !== "None")) {
    return true;
  }
  const globals = normalizeLoaderGlobals(normalized.loader_globals || {});
  for (const [key, defaultValue] of Object.entries(DORA_LOADER_GLOBAL_DEFAULTS)) {
    const value = Object.prototype.hasOwnProperty.call(globals, key)
      ? globals[key]
      : defaultValue;
    if (value !== defaultValue) return true;
  }
  return false;
}

function synchronizeConnectedLoadersAfterLibraryLoad(managerNode) {
  if (!managerNode) return 0;
  const current = getRenderableState(managerNode);
  const selection = ensureSelection(managerNode, current.state);
  const character = selection.character;
  const prompt = selection.prompt;

  // A durable saved preset is authoritative when its workflow binding is restored:
  // reflect the state that will execute into the visible loader immediately.
  if (
    character
    && character.id !== "default_character"
    && !character.__dsm_ephemeral
    && prompt
    && !prompt.__dsm_ephemeral
  ) {
    return syncCharacterLoaderStacksToConnectedNodes(managerNode, character);
  }

  // The built-in default is only a placeholder and is not stored in the library.
  // If it controls a configured loader, capture that visible state and let the normal
  // edited-default materialization path create a durable preset. This prevents the
  // backend's empty default stack from silently replacing the visible loader at run time.
  if (character?.id === "default_character" && !character.__dsm_ephemeral) {
    const hasMeaningfulLoaderState = getManagedLoaderNodes(managerNode).some((loader, index) => {
      const stack = extractLoraStackFromNode(loader, index);
      return stack ? loaderStackHasMeaningfulState(stack) : false;
    });
    return hasMeaningfulLoaderState
      ? syncConnectedLoaderStateIntoManager(managerNode)
      : 0;
  }

  // Missing/ephemeral selections are intentionally not allowed to rewrite either side.
  return 0;
}

function syncLoaderStateIntoConnectedManagers(loaderNode, details = {}) {
  if (!loaderNode) return 0;
  let changed = 0;
  for (const managerNode of stateLibraryClient.nodes) {
    if (!getManagedLoaderNodes(managerNode).includes(loaderNode)) continue;
    changed += syncConnectedLoaderStateIntoManager(managerNode, loaderNode, {
      previousSlot: details?.previousSlot ?? null,
    });
  }
  return changed;
}

function installLoaderStateSyncApi() {
  globalThis.__doraStateManagerSyncApi = {
    loaderStateChanged(loaderNode, details = {}) {
      return syncLoaderStateIntoConnectedManagers(loaderNode, details);
    },
  };
}

async function waitForStateManagerLibraryIdle(timeoutMs = 10000) {
  const deadline = Date.now() + Math.max(100, Number(timeoutMs) || 10000);
  while ((stateLibraryClient.writing || stateLibraryClient.pending.length) && Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 10));
  }
  if (stateLibraryClient.writing || stateLibraryClient.pending.length) {
    throw new Error("Timed out while saving the State Manager prompt.");
  }
  if (stateLibraryClient.blocked) {
    throw new Error("State Manager library writes are blocked; reload the State Manager library before applying the prompt.");
  }
}

async function updateManagedStateTextBox(managerNode, textNode, text, { persist = true, render = true } = {}) {
  if (!isStateManagerNode(managerNode)) {
    throw new Error("The connected state_control source is not a State Manager node.");
  }
  if (!isStateTextNode(textNode)) {
    throw new Error("The managed Sequence Prompt source is not a State Manager Text Box.");
  }
  if (!getControlledNodes(managerNode).includes(textNode)) {
    throw new Error("The State Manager does not own the connected Text Box through state_control.");
  }

  const role = getStateTextRole(textNode);
  const slot = getStateTextSlot(textNode, role, "default");
  const value = String(text ?? "");
  const label = stateTextLabel(textNode, role, slot);

  if (persist) {
    // Drain ordinary State Manager edits first. External integrations then update
    // exactly one persistent text box through the request-user-scoped backend
    // store instead of replacing the whole library from browser state.
    await waitForStateManagerLibraryIdle();

    const current = getRenderableState(managerNode);
    const nextState = structuredCloneCompat(current.state);
    const { prompt } = ensureSelection(managerNode, nextState);
    if (!prompt || prompt.__dsm_ephemeral) {
      throw new Error("The selected State Manager prompt is not available locally.");
    }

    const widgets = getWidgets(managerNode);
    const characterId = String(widgetValue(widgets.characterWidget, "") || "");
    const promptId = String(widgetValue(widgets.promptWidget, "") || "");
    const snapshot = await stateLibraryRequest(
      `/characters/${encodeURIComponent(characterId)}/prompts/${encodeURIComponent(promptId)}/text-box`,
      {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          expected_revision: stateLibraryClient.revision,
          role,
          slot,
          label,
          text: value,
        }),
      },
    );

    if (!installLibrarySnapshot(snapshot)) {
      throw new Error("State Manager rejected the managed prompt snapshot as stale.");
    }
    refreshNodeFromLibrary(managerNode, {
      status: "Updated managed prompt text from an external integration.",
    });

    const persistedCharacter = (stateLibraryClient.state?.characters || []).find((item) => item?.id === characterId);
    const persistedPrompt = persistedCharacter?.prompts?.find((item) => item?.id === promptId);
    const persistedBox = persistedPrompt
      ? findPromptTextBox(persistedPrompt, role, slot, { allowRoleFallback: false })
      : null;
    if (!persistedBox || String(persistedBox.text ?? "") !== value) {
      throw new Error(
        `State Manager prompt write did not persist the selected ${role}/${slot} text exactly; refusing to report success.`
      );
    }

    applyTextToNode(textNode, value, role);
    mirrorStateTextToDownstreamWidgets(textNode, value, role);
    markDownstreamDirty(textNode);
    if (render) scheduleRender(managerNode);

    return {
      status: "updated",
      role,
      slot,
      character_id: characterId,
      prompt_id: promptId,
      persistent_verified: true,
      library_revision: stateLibraryClient.revision,
      contract_version: 4,
      write_revision: "backend-write-v1",
    };
  }

  const current = getRenderableState(managerNode);
  const nextState = structuredCloneCompat(current.state);
  const { prompt } = ensureSelection(managerNode, nextState);
  if (!prompt || prompt.__dsm_ephemeral) {
    throw new Error("The selected State Manager prompt is not available locally.");
  }
  setPromptTextBox(prompt, role, slot, value, label);
  updateState(managerNode, nextState, current.uiState, {
    status: "Updated managed prompt text from an external integration.",
    persist: false,
    render,
  });
  applyTextToNode(textNode, value, role);
  mirrorStateTextToDownstreamWidgets(textNode, value, role);
  markDownstreamDirty(textNode);

  const widgets = getWidgets(managerNode);
  return {
    status: "updated",
    role,
    slot,
    character_id: String(widgetValue(widgets.characterWidget, "") || ""),
    prompt_id: String(widgetValue(widgets.promptWidget, "") || ""),
    persistent_verified: false,
  };
}

async function updateManagedPromptDocument(
  managerNode,
  textNode,
  {
    text,
    prompt_document,
    role: requestedRole = null,
    slot: requestedSlot = null,
    label: requestedLabel = "",
  },
  { render = true } = {},
) {
  if (!isStateManagerNode(managerNode)) {
    throw new Error("The connected state_control source is not a State Manager node.");
  }
  if (textNode != null) {
    if (!isStateTextNode(textNode)) {
      throw new Error("The managed Sequence Prompt source is not a State Manager Text Box.");
    }
    if (!getControlledNodes(managerNode).includes(textNode)) {
      throw new Error("The State Manager does not own the connected Text Box through state_control.");
    }
  }

  const document = normalizePromptDocument(prompt_document, { preserveFuture: false });
  if (!document) throw new Error("prompt_document is required.");
  const role = textNode
    ? getStateTextRole(textNode)
    : normalizeTextRole(requestedRole, "generic");
  const slot = textNode
    ? getStateTextSlot(textNode, role, "default")
    : normalizeTextSlot(requestedSlot, "default");
  const value = String(text ?? "");

  await waitForStateManagerLibraryIdle();
  const current = getRenderableState(managerNode);
  const nextState = structuredCloneCompat(current.state);
  const { prompt } = ensureSelection(managerNode, nextState);
  if (!prompt || prompt.__dsm_ephemeral) {
    throw new Error("The selected State Manager prompt is not available locally.");
  }

  const resolvedRole = role || "generic";
  const resolvedSlot = slot || "default";
  const selectedBox = findPromptTextBox(
    prompt,
    resolvedRole,
    resolvedSlot,
    { allowRoleFallback: false },
  );
  const label = String(
    requestedLabel
    || selectedBox?.label
    || (textNode ? stateTextLabel(textNode, resolvedRole, resolvedSlot) : `${resolvedRole} ${resolvedSlot}`)
  );
  const widgets = getWidgets(managerNode);
  const characterId = String(widgetValue(widgets.characterWidget, "") || "");
  const promptId = String(widgetValue(widgets.promptWidget, "") || "");

  const receipt = await stateLibraryRequest(
    `/characters/${encodeURIComponent(characterId)}/prompts/${encodeURIComponent(promptId)}/prompt-document`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        expected_revision: stateLibraryClient.revision,
        role: resolvedRole,
        slot: resolvedSlot,
        label,
        text: value,
        prompt_document: document,
      }),
    },
  );

  if (
    receipt?.persistent_verified !== true
    || receipt?.contract_version !== 5
    || receipt?.write_revision !== "backend-document-write-v1"
    || canonicalJson(receipt?.prompt_document) !== canonicalJson(document)
  ) {
    throw new Error("State Manager did not return the exact v5 prompt-document persistence receipt.");
  }
  if (!installLibrarySnapshot(receipt?.snapshot)) {
    throw new Error("State Manager rejected the managed prompt-document snapshot as stale.");
  }

  const persistedCharacter = (stateLibraryClient.state?.characters || []).find(
    (item) => item?.id === characterId,
  );
  const persistedPrompt = persistedCharacter?.prompts?.find((item) => item?.id === promptId);
  const persistedBox = persistedPrompt
    ? findPromptTextBox(persistedPrompt, resolvedRole, resolvedSlot, { allowRoleFallback: false })
    : null;
  if (
    !persistedBox
    || String(persistedBox.text ?? "") !== value
    || canonicalJson(persistedBox.prompt_document) !== canonicalJson(document)
  ) {
    throw new Error(
      `State Manager prompt-document write did not persist ${resolvedRole}/${resolvedSlot} exactly.`,
    );
  }

  refreshNodeFromLibrary(managerNode, {
    status: "Saved prompt interpretation metadata.",
  });
  if (textNode) {
    applyTextToNode(textNode, value, resolvedRole);
    mirrorStateTextToDownstreamWidgets(textNode, value, resolvedRole);
    markDownstreamDirty(textNode);
  }
  if (render) scheduleRender(managerNode);
  return receipt;
}


function installStateManagerPromptIntegrationApi() {
  globalThis.__doraStateManagerPromptApi = {
    contract_version: 5,
    capabilities: Object.freeze([
      "authoritative_persistent_text_v1",
      "impact_wildcard_queue_bridge_v1",
      "backend_impact_prompt_bridge_v1",
      "backend_persistent_text_write_v1",
      "prompt_document_v1",
    ]),
    async setTextBox(managerNode, textNode, text) {
      // Exact v4 compatibility: this method and its backend receipt remain v4.
      return updateManagedStateTextBox(managerNode, textNode, text, { persist: true });
    },
    async setPromptDocument(managerNode, textNode, payload) {
      if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
        throw new Error("setPromptDocument requires {text, prompt_document}.");
      }
      return updateManagedPromptDocument(managerNode, textNode, payload, { render: true });
    },
  };
}

function getWidgetMap(node) {
  const map = new Map();
  for (const widget of node?.widgets || []) {
    if (!widget?.name) continue;
    map.set(String(widget.name).toLowerCase(), widget);
  }
  return map;
}

function syncNodeWidgetsValueCache(widgetNode, widget) {
  const widgets = widgetNode?.widgets || [];
  const index = widgets.indexOf(widget);
  if (index < 0) return;
  if (!Array.isArray(widgetNode.widgets_values)) widgetNode.widgets_values = [];
  widgetNode.widgets_values[index] = widget.value;
}

function setNodeWidget(widgetNode, widget, value) {
  if (!widget) return false;
  widget.value = value;
  widget.callback?.(value);
  widgetNode?.onWidgetChanged?.(widget.name, value, widget.value, widget);
  markNodeDirty(widgetNode);
  return true;
}

function setMirroredNodeWidget(widgetNode, widget, value) {
  if (!widget) return false;
  const oldValue = widget.value;
  widget.value = value;
  syncNodeWidgetsValueCache(widgetNode, widget);
  if (Object.is(oldValue, value)) return false;
  widget.callback?.call?.(widget, value, app?.canvas, widgetNode, null, null);
  widgetNode?.onWidgetChanged?.(widget.name, value, oldValue, widget);
  markNodeDirty(widgetNode);
  return true;
}

function isTextWidget(widget) {
  if (!widget) return false;
  if (typeof widget.value === "string") return true;
  const t = String(widget.type ?? "").toLowerCase();
  return t === "string" || t === "text" || t === "customtext";
}

function findTextWidget(node, role = "", inputName = "") {
  const widgets = node?.widgets || [];
  const hints = [];
  const roleText = String(role || "").toLowerCase();
  const inputText = String(inputName || "").toLowerCase();
  if (inputText) hints.push(inputText);
  if (roleText === "positive") hints.push("positive", "pos", "prompt");
  if (roleText === "negative") hints.push("negative", "neg");
  hints.push(...TEXT_WIDGET_NAMES);

  for (const hint of hints) {
    const exact = widgets.find((w) => isTextWidget(w) && String(w.name ?? "").toLowerCase() === hint);
    if (exact) return exact;
  }
  for (const hint of hints) {
    const partial = widgets.find((w) => isTextWidget(w) && `${w.name ?? ""} ${w.label ?? ""}`.toLowerCase().includes(hint));
    if (partial) return partial;
  }
  return widgets.find(isTextWidget) || null;
}

function extractTextFromNode(sourceNode, role = "", inputName = "") {
  const widget = findTextWidget(sourceNode, role, inputName);
  return typeof widget?.value === "string" ? widget.value : "";
}

function applyTextToNode(targetNode, text, role = "", inputName = "") {
  const widget = findTextWidget(targetNode, role, inputName);
  return setNodeWidget(targetNode, widget, String(text ?? ""));
}


function textInputLooksMirrorable(inputName) {
  return /text|prompt|wildcard|positive|negative|populated|string/i.test(String(inputName ?? ""));
}

function widgetByExactName(node, name) {
  const wanted = String(name ?? "").toLowerCase();
  return (node?.widgets || []).find((widget) => String(widget?.name ?? "").toLowerCase() === wanted) || null;
}

function isImpactWildcardNode(node) {
  const text = nodeNameText(node);
  if (/ImpactWildcard(?:Processor|Encode)?/i.test(text)) return true;
  return !!(widgetByExactName(node, "wildcard_text") && widgetByExactName(node, "populated_text"));
}

function mirrorTextToImpactWildcardNode(targetNode, text, inputName = "") {
  if (!isImpactWildcardNode(targetNode)) return false;
  const input = String(inputName ?? "").toLowerCase();
  const next = String(text ?? "");
  let changed = 0;

  // ImpactWildcardProcessor and ImpactWildcardEncode execute from populated_text.
  // wildcard_text is mostly a UI/template field; if only that widget changes,
  // the backend can keep processing the previous populated_text value.
  const populated = widgetByExactName(targetNode, "populated_text");
  if (populated && setMirroredNodeWidget(targetNode, populated, next)) changed += 1;

  // Keep wildcard_text visually synchronized when the State Manager is connected
  // to that input, or when no specific input name is available.
  if (!input || input === "wildcard_text") {
    const wildcard = widgetByExactName(targetNode, "wildcard_text");
    if (wildcard && wildcard !== populated && setMirroredNodeWidget(targetNode, wildcard, next)) changed += 1;
  }

  return changed > 0;
}

function mirrorTextToLinkedWidgetTarget(targetNode, text, role = "", inputName = "") {
  if (!targetNode || isStateManagerNode(targetNode)) return false;
  if (isImpactWildcardNode(targetNode) && mirrorTextToImpactWildcardNode(targetNode, text, inputName)) return true;
  if (inputName && !textInputLooksMirrorable(inputName) && !isPromptLikeNode(targetNode)) return false;
  const widget = findTextWidget(targetNode, role, inputName);
  if (!widget) return false;
  return setMirroredNodeWidget(targetNode, widget, String(text ?? ""));
}

function mirrorStateTextToDownstreamWidgets(sourceNode, text, role = "") {
  let changed = 0;
  const changedTargets = [];
  for (const target of getOutputTargets(sourceNode, STATE_TEXT_OUTPUT_NAMES)) {
    if (target.node === sourceNode) continue;
    if (mirrorTextToLinkedWidgetTarget(target.node, text, role, target.inputName)) {
      changed += 1;
      changedTargets.push(target.node);
    }
  }
  for (const targetNode of changedTargets) markDownstreamDirty(targetNode);
  return changed;
}

function syncStateTextNodeDownstream(sourceNode) {
  if (!sourceNode || !isStateTextNode(sourceNode)) return 0;
  const role = getStateTextRole(sourceNode);
  const text = extractTextFromNode(sourceNode, role);
  return mirrorStateTextToDownstreamWidgets(sourceNode, text, role);
}

function isJsonSafeWidgetValue(value) {
  if (value == null) return true;
  if (["string", "number", "boolean"].includes(typeof value)) return true;
  if (Array.isArray(value)) return value.every(isJsonSafeWidgetValue);
  if (typeof value === "object") {
    try {
      const encoded = JSON.stringify(value);
      return encoded.length < 20000;
    } catch {
      return false;
    }
  }
  return false;
}

function nodeIdentity(node) {
  return {
    id: node?.id ?? null,
    type: String(node?.type ?? ""),
    comfyClass: String(node?.comfyClass ?? ""),
    title: String(node?.title ?? ""),
  };
}

function nodeIdentityKey(identity) {
  return `${identity.comfyClass || identity.type || "?"}::${identity.title || ""}`;
}

function isSeedNode(node) {
  const text = nodeNameText(node);
  if (/rgthree/i.test(text) && /seed/i.test(text)) return true;
  if (/seed/i.test(text)) return true;
  return (node?.widgets || []).some((widget) => SEED_HINT_RE.test(`${widget?.name ?? ""} ${widget?.label ?? ""}`));
}

function isPromptLikeNode(node) {
  if (isStateTextNode(node)) return true;
  const text = nodeNameText(node);
  if (SKIP_SETTING_NODE_RE.test(text)) return true;
  return (node?.widgets || []).some((widget) => isTextWidget(widget) && /prompt|text|positive|negative/i.test(`${widget.name ?? ""} ${widget.label ?? ""}`));
}

function captureNodeSnapshot(node) {
  if (!node || isStateManagerNode(node) || isDoraLoaderNode(node)) return null;
  const widgets = {};
  for (const widget of node.widgets || []) {
    if (!widget?.name) continue;
    if (widget.serialize === false) continue;
    if (String(widget.type ?? "").toLowerCase() === "button") continue;
    if (!isJsonSafeWidgetValue(widget.value)) continue;
    if (/seed/i.test(widget.name)) continue;
    widgets[widget.name] = structuredCloneCompat(widget.value);
  }
  if (!Object.keys(widgets).length) return null;
  const identity = nodeIdentity(node);
  return {
    version: 1,
    identity,
    key: nodeIdentityKey(identity),
    widgets,
  };
}

function normalizeSeedFromWidgets(widgets, fallback = null) {
  if (!widgets || typeof widgets !== "object") return fallback;
  for (const key of ["seed", "noise_seed", "value"]) {
    if (Object.prototype.hasOwnProperty.call(widgets, key)) return normalizeSeedInteger(widgets[key], fallback ?? 0);
  }
  for (const [key, value] of Object.entries(widgets)) {
    if (/seed/i.test(key)) return normalizeSeedInteger(value, fallback ?? 0);
  }
  return fallback;
}

function normalizeNodeSnapshots(raw) {
  if (!Array.isArray(raw)) return [];
  return raw.filter((item) => item && typeof item === "object" && item.widgets && typeof item.widgets === "object");
}

function mergeCapturedSettings(prompt, nodes, { replaceNodes = true } = {}) {
  const settings = normalizeSettings(prompt.settings);
  const snapshots = nodes.map(captureNodeSnapshot).filter(Boolean);
  if (snapshots.length) {
    if (replaceNodes) {
      settings.nodes = snapshots;
    } else {
      const byKey = new Map(normalizeNodeSnapshots(settings.nodes).map((snap) => [snap.key || nodeIdentityKey(snap.identity || {}), snap]));
      for (const snap of snapshots) byKey.set(snap.key || nodeIdentityKey(snap.identity || {}), snap);
      settings.nodes = [...byKey.values()];
    }
  }

  prompt.settings = settings;
  return snapshots;
}

function nodeMatchesSnapshot(node, snapshot) {
  if (!node || !snapshot) return false;
  const identity = snapshot.identity || {};
  if (identity.id != null && node.id != null && String(identity.id) === String(node.id)) return true;
  const nodeClass = String(node.comfyClass || node.type || "");
  const snapClass = String(identity.comfyClass || identity.type || "");
  const nodeTitle = String(node.title || "");
  const snapTitle = String(identity.title || "");
  if (nodeClass && snapClass && nodeClass === snapClass && (!snapTitle || nodeTitle === snapTitle)) return true;
  if (snapshot.key && snapshot.key === nodeIdentityKey(nodeIdentity(node))) return true;
  return false;
}

function findSnapshotForNode(settings, node) {
  const normalized = normalizeSettings(settings);
  const snapshots = normalizeNodeSnapshots(normalized.nodes);
  return snapshots.find((snap) => nodeMatchesSnapshot(node, snap)) || null;
}

function applySnapshotToNode(node, snapshot) {
  if (!node || !snapshot?.widgets) return 0;
  let changed = 0;
  const widgetMap = getWidgetMap(node);
  for (const [name, value] of Object.entries(snapshot.widgets)) {
    const widget = widgetMap.get(String(name).toLowerCase());
    if (!widget) continue;
    if (setNodeWidget(node, widget, structuredCloneCompat(value))) changed += 1;
  }
  return changed;
}

function applySettingsToNodes(nodes, settings) {
  let changedNodes = 0;
  for (const node of nodes) {
    const snapshot = findSnapshotForNode(settings, node);
    let changed = snapshot ? applySnapshotToNode(node, snapshot) : 0;
    if (changed > 0) changedNodes += 1;
  }
  return changedNodes;
}

function saveConnectedState(targetNode, character, prompt) {
  const changes = [];
  const controlledNodes = getControlledNodes(targetNode).filter((node) => node && node !== targetNode);

  // Preferred save/load-only path: manager.state_control -> target.state_control.
  const controlledLoaderTargets = controlledNodes.filter(isDoraLoaderNode);
  const legacyLoaderTargets = controlledLoaderTargets.length ? [] : uniqueNodes([...getOutputTargets(targetNode, OUTPUT_NAMES.lora)]).filter(isDoraLoaderNode);
  const loaderTargets = controlledLoaderTargets.length ? controlledLoaderTargets : legacyLoaderTargets;
  let savedLoaders = 0;
  loaderTargets.forEach((loader, index) => {
    const stack = extractLoraStackFromNode(loader, index);
    if (!stack) return;
    setCharacterLoaderStack(character, stack);
    savedLoaders += 1;
  });
  if (savedLoaders) changes.push(`${savedLoaders} LoRA loader${savedLoaders === 1 ? "" : "s"}`);

  const controlledTextNodes = controlledNodes.filter(isStateTextNode);
  const usedTextKeys = new Set();
  const savedTextCounts = { positive: 0, negative: 0, generic: 0 };
  for (const [index, textNode] of controlledTextNodes.entries()) {
    const role = getStateTextRole(textNode);
    const slot = ensureUniqueStateTextSlot(textNode, role, usedTextKeys, index);
    const value = extractTextFromNode(textNode, role);
    const box = setPromptTextBox(prompt, role, slot, value, stateTextLabel(textNode, role, slot));
    if (textNode.__semantic) box.semantic_document = structuredCloneCompat(textNode.__semantic);
    savedTextCounts[role] = (savedTextCounts[role] || 0) + 1;
  }
  if (savedTextCounts.positive) changes.push(`${savedTextCounts.positive} positive text box${savedTextCounts.positive === 1 ? "" : "es"}`);
  if (savedTextCounts.negative) changes.push(`${savedTextCounts.negative} negative text box${savedTextCounts.negative === 1 ? "" : "es"}`);
  if (savedTextCounts.generic) changes.push(`${savedTextCounts.generic} generic text box${savedTextCounts.generic === 1 ? "" : "es"}`);

  // Compatibility fallback for old graphs. Avoid depending on this for normal use;
  // it can make editable widgets link-controlled if users connect STRING outputs.
  if (!savedTextCounts.positive) {
    for (const target of getOutputTargets(targetNode, OUTPUT_NAMES.positive)) {
      const widget = findTextWidget(target.node, "positive", target.inputName);
      if (widget) {
        setPromptTextBox(prompt, "positive", "default", typeof widget.value === "string" ? widget.value : "", "Default positive");
        changes.push("positive prompt template");
        break;
      }
    }
  }
  if (!savedTextCounts.negative) {
    for (const target of getOutputTargets(targetNode, OUTPUT_NAMES.negative)) {
      const widget = findTextWidget(target.node, "negative", target.inputName);
      if (widget) {
        setPromptTextBox(prompt, "negative", "default", typeof widget.value === "string" ? widget.value : "", "Default negative");
        changes.push("negative prompt template");
        break;
      }
    }
  }
  syncPromptTextMirror(prompt);

  const controlledSettingTargets = controlledNodes.filter((node) =>
    node !== targetNode && !isDoraLoaderNode(node) && !isStateTextNode(node)
  );
  const legacySettingTargets = controlledSettingTargets.length ? [] : uniqueNodes([
    ...getOutputTargets(targetNode, OUTPUT_NAMES.settings),
  ]).filter((node) => node !== targetNode && !isDoraLoaderNode(node) && !isStateTextNode(node));
  const settingTargets = controlledSettingTargets.length ? controlledSettingTargets : legacySettingTargets;
  const snapshots = mergeCapturedSettings(prompt, settingTargets, { replaceNodes: true });
  if (snapshots.length) changes.push(`settings from ${snapshots.length} node${snapshots.length === 1 ? "" : "s"}`);
  return [...new Set(changes)];
}


function applyConnectedState(targetNode, character, prompt) {
  const changes = [];
  const controlledNodes = getControlledNodes(targetNode).filter((node) => node && node !== targetNode);

  const controlledLoaderTargets = controlledNodes.filter(isDoraLoaderNode);
  const legacyLoaderTargets = controlledLoaderTargets.length ? [] : uniqueNodes([...getOutputTargets(targetNode, OUTPUT_NAMES.lora)]).filter(isDoraLoaderNode);
  const loaderTargets = controlledLoaderTargets.length ? controlledLoaderTargets : legacyLoaderTargets;
  let loaderChanged = 0;
  for (const loader of loaderTargets) if (applyLoraStackToNode(loader, character)) loaderChanged += 1;
  if (loaderChanged) changes.push(`LoRA stacks to ${loaderChanged} loader${loaderChanged === 1 ? "" : "s"}`);

  const controlledTextNodes = controlledNodes.filter(isStateTextNode);
  let posChanged = 0;
  let negChanged = 0;
  let genericChanged = 0;
  const usedTextKeys = new Set();
  for (const [index, textNode] of controlledTextNodes.entries()) {
    const role = getStateTextRole(textNode);
    const slot = ensureUniqueStateTextSlot(textNode, role, usedTextKeys, index);
    const saved = findPromptTextBox(prompt, role, slot, { allowRoleFallback: false });
    if (!saved) continue;
    if (textNode.__center) {
      restoreBox(textNode, targetNode, true);
      continue;
    }
    if (applyTextToNode(textNode, saved.text, role)) {
      mirrorStateTextToDownstreamWidgets(textNode, saved.text, role);
      if (role === "positive") posChanged += 1;
      else if (role === "negative") negChanged += 1;
      else genericChanged += 1;
    }
  }

  if (!controlledTextNodes.length) {
    for (const target of getOutputTargets(targetNode, OUTPUT_NAMES.positive)) {
      if (applyTextToNode(target.node, getPromptText(prompt, "positive", "default"), "positive", target.inputName)) {
        posChanged += 1;
        break;
      }
    }
    for (const target of getOutputTargets(targetNode, OUTPUT_NAMES.negative)) {
      if (applyTextToNode(target.node, getPromptText(prompt, "negative", "default"), "negative", target.inputName)) {
        negChanged += 1;
        break;
      }
    }
  }

  if (posChanged) changes.push(`positive template to ${posChanged} node${posChanged === 1 ? "" : "s"}`);
  if (negChanged) changes.push(`negative template to ${negChanged} node${negChanged === 1 ? "" : "s"}`);
  if (genericChanged) changes.push(`generic text to ${genericChanged} node${genericChanged === 1 ? "" : "s"}`);

  const controlledSettingTargets = controlledNodes.filter((node) =>
    node !== targetNode && !isDoraLoaderNode(node) && !isStateTextNode(node)
  );
  const legacySettingTargets = controlledSettingTargets.length ? [] : uniqueNodes([
    ...getOutputTargets(targetNode, OUTPUT_NAMES.settings),
  ]).filter((node) => node !== targetNode && !isDoraLoaderNode(node) && !isStateTextNode(node));
  const settingTargets = controlledSettingTargets.length ? controlledSettingTargets : legacySettingTargets;
  const settingsChanged = applySettingsToNodes(settingTargets, prompt.settings);
  if (settingsChanged) changes.push(`settings to ${settingsChanged} node${settingsChanged === 1 ? "" : "s"}`);
  return changes;
}


function classifySelectedTextNodes(nodes) {
  const textNodes = nodes
    .map((node) => ({
      node,
      text: extractTextFromNode(node, isStateTextNode(node) ? getStateTextRole(node) : ""),
      name: nodeNameText(node),
      role: isStateTextNode(node) ? getStateTextRole(node) : "",
    }))
    .filter((item) => item.text || findTextWidget(item.node));
  const negative = textNodes.find((item) => item.role === "negative") || textNodes.find((item) => NEGATIVE_HINT_RE.test(item.name));
  const positive = textNodes.find((item) => item.role === "positive") || textNodes.find((item) => item !== negative && POSITIVE_HINT_RE.test(item.name)) || textNodes.find((item) => item !== negative);
  const fallbackNegative = negative || (textNodes.length >= 2 ? textNodes.find((item) => item !== positive) : null);
  return { positive, negative: fallbackNegative, used: [positive?.node, fallbackNegative?.node].filter(Boolean) };
}

function saveSelectedState(targetNode, character, prompt) {
  const selected = getSelectedGraphNodes().filter((node) => node && node !== targetNode);
  const changes = [];
  const loaders = selected.filter(isDoraLoaderNode);
  let savedLoaders = 0;
  loaders.forEach((loader, index) => {
    const stack = extractLoraStackFromNode(loader, index);
    if (!stack) return;
    setCharacterLoaderStack(character, stack);
    savedLoaders += 1;
  });
  if (savedLoaders) changes.push(`${savedLoaders} LoRA loader${savedLoaders === 1 ? "" : "s"}`);

  const selectedStateTextNodes = selected.filter(isStateTextNode);
  const usedTextKeys = new Set();
  const savedTextCounts = { positive: 0, negative: 0, generic: 0 };
  for (const [index, textNode] of selectedStateTextNodes.entries()) {
    const role = getStateTextRole(textNode);
    const slot = ensureUniqueStateTextSlot(textNode, role, usedTextKeys, index);
    setPromptTextBox(prompt, role, slot, extractTextFromNode(textNode, role), stateTextLabel(textNode, role, slot));
    savedTextCounts[role] = (savedTextCounts[role] || 0) + 1;
  }
  if (savedTextCounts.positive) changes.push(`${savedTextCounts.positive} positive text box${savedTextCounts.positive === 1 ? "" : "es"}`);
  if (savedTextCounts.negative) changes.push(`${savedTextCounts.negative} negative text box${savedTextCounts.negative === 1 ? "" : "es"}`);
  if (savedTextCounts.generic) changes.push(`${savedTextCounts.generic} generic text box${savedTextCounts.generic === 1 ? "" : "es"}`);

  const classified = selectedStateTextNodes.length ? { used: [] } : classifySelectedTextNodes(selected.filter((node) => !isDoraLoaderNode(node) && !isSeedNode(node)));
  if (classified.positive) {
    setPromptTextBox(prompt, "positive", "default", classified.positive.text, "Default positive");
    changes.push("positive prompt template");
  }
  if (classified.negative) {
    setPromptTextBox(prompt, "negative", "default", classified.negative.text, "Default negative");
    changes.push("negative prompt template");
  }
  syncPromptTextMirror(prompt);

  const used = new Set([...loaders, ...selectedStateTextNodes, ...(classified.used || [])].filter(Boolean));
  const settingNodes = selected.filter((node) => !used.has(node));
  const snapshots = mergeCapturedSettings(prompt, settingNodes, { replaceNodes: true });
  if (snapshots.length) changes.push(`settings from ${snapshots.length} node${snapshots.length === 1 ? "" : "s"}`);
  return [...new Set(changes)];
}


function applySelectedState(targetNode, character, prompt) {
  const selected = getSelectedGraphNodes().filter((node) => node && node !== targetNode);
  const changes = [];
  const loaderTargets = selected.filter(isDoraLoaderNode);
  let loaderChanged = 0;
  for (const loader of loaderTargets) if (applyLoraStackToNode(loader, character)) loaderChanged += 1;
  if (loaderChanged) changes.push(`LoRA stacks to ${loaderChanged} loader${loaderChanged === 1 ? "" : "s"}`);

  const selectedStateTextNodes = selected.filter(isStateTextNode);
  const usedTextKeys = new Set();
  const changedTextCounts = { positive: 0, negative: 0, generic: 0 };
  for (const [index, textNode] of selectedStateTextNodes.entries()) {
    const role = getStateTextRole(textNode);
    const slot = ensureUniqueStateTextSlot(textNode, role, usedTextKeys, index);
    const saved = findPromptTextBox(prompt, role, slot, { allowRoleFallback: false });
    if (saved && applyTextToNode(textNode, saved.text, role)) {
      mirrorStateTextToDownstreamWidgets(textNode, saved.text, role);
      changedTextCounts[role] = (changedTextCounts[role] || 0) + 1;
    }
  }
  if (changedTextCounts.positive) changes.push(`positive template to ${changedTextCounts.positive} node${changedTextCounts.positive === 1 ? "" : "s"}`);
  if (changedTextCounts.negative) changes.push(`negative template to ${changedTextCounts.negative} node${changedTextCounts.negative === 1 ? "" : "s"}`);
  if (changedTextCounts.generic) changes.push(`generic text to ${changedTextCounts.generic} node${changedTextCounts.generic === 1 ? "" : "s"}`);

  const classified = selectedStateTextNodes.length ? { used: [] } : classifySelectedTextNodes(selected.filter((node) => !isDoraLoaderNode(node) && !isSeedNode(node)));
  if (classified.positive && applyTextToNode(classified.positive.node, getPromptText(prompt, "positive", "default"), "positive")) changes.push("positive template");
  if (classified.negative && applyTextToNode(classified.negative.node, getPromptText(prompt, "negative", "default"), "negative")) changes.push("negative template");

  const used = new Set([...loaderTargets, ...selectedStateTextNodes, ...(classified.used || [])].filter(Boolean));
  const settingNodes = selected.filter((node) => !used.has(node));
  const settingsChanged = applySettingsToNodes(settingNodes, prompt.settings);
  if (settingsChanged) changes.push(`settings to ${settingsChanged} node${settingsChanged === 1 ? "" : "s"}`);
  return changes;
}


async function uploadThumbnailFile(file) {
  const body = new FormData();
  body.append("image", file);
  body.append("type", "input");
  body.append("subfolder", THUMBNAIL_SUBFOLDER);
  const response = await api.fetchApi("/upload/image", { method: "POST", body });
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  const payload = await response.json();
  const filename = String(payload?.name ?? "").trim();
  if (!filename) throw new Error("upload returned no filename");
  return {
    filename,
    subfolder: String(payload?.subfolder ?? THUMBNAIL_SUBFOLDER).trim(),
    type: String(payload?.type ?? "input").trim() || "input",
    cacheKey: String(Date.now()),
  };
}

function stopComfyFileDropEvent(event) {
  event.preventDefault();
  event.stopPropagation();
  event.stopImmediatePropagation?.();
}

function makeButton(label, callback, title = "") {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = label;
  if (title) button.title = title;
  button.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    callback(event);
  });
  return button;
}

function makeInput(value, onChange, attrs = {}) {
  const input = document.createElement("input");
  input.value = value ?? "";
  Object.assign(input, attrs);
  input.addEventListener("change", () => onChange(input.value));
  return input;
}

function makeTextarea(value, onChange, attrs = {}) {
  const textarea = document.createElement("textarea");
  textarea.value = value ?? "";
  Object.assign(textarea, attrs);
  textarea.addEventListener("input", () => onChange(textarea.value));
  return textarea;
}

function makeCheckbox(value, onChange) {
  const input = document.createElement("input");
  input.type = "checkbox";
  input.checked = Boolean(value);
  input.addEventListener("change", () => onChange(input.checked));
  return input;
}

function makeSelect(values, selected, onChange) {
  const select = document.createElement("select");
  for (const value of values) {
    const option = document.createElement("option");
    option.value = typeof value === "object" ? value.value : value;
    option.textContent = typeof value === "object" ? value.label : value;
    select.appendChild(option);
  }
  select.value = selected;
  select.addEventListener("change", () => onChange(select.value));
  return select;
}

function labelledControl(labelText, control) {
  const label = document.createElement("label");
  label.className = "dsm-labelled";
  const span = document.createElement("span");
  span.textContent = labelText;
  label.append(span, control);
  return label;
}

function makeInlineCheckbox(labelText, value, onChange, description = "") {
  const label = document.createElement("label");
  label.className = "dsm-checkline";
  const input = document.createElement("input");
  input.type = "checkbox";
  input.checked = Boolean(value);
  const text = document.createElement("span");
  text.className = "dsm-checkline-text";
  const main = document.createElement("strong");
  main.textContent = labelText;
  text.appendChild(main);
  if (description) {
    const detail = document.createElement("small");
    detail.textContent = description;
    text.appendChild(detail);
  }
  input.addEventListener("change", () => onChange(input.checked));
  label.append(input, text);
  return label;
}

function setPanel(node, panel) {
  const { state, uiState } = getCurrentState(node);
  updateState(node, state, { ...uiState, panel });
}

function queueCharacterIdsExplicit(state, uiState) {
  const available = new Set((state?.characters || []).map((character) => character.id));
  return normalizeIdList(uiState?.queue_character_ids).filter((id) => available.has(id));
}

function validQueueCharacterIds(state, uiState, fallbackId = "") {
  const available = new Set((state?.characters || []).map((character) => character.id));
  const ids = queueCharacterIdsExplicit(state, uiState);
  if (ids.length) return ids;
  return fallbackId && available.has(fallbackId) ? [fallbackId] : [];
}

function toggleQueueCharacterId(state, uiState, characterId, enabled) {
  const ids = queueCharacterIdsExplicit(state, uiState);
  const next = ids.filter((id) => id !== characterId);
  if (enabled) next.push(characterId);
  return [...new Set(next)];
}

function characterNamesForIds(state, ids) {
  const byId = new Map((state?.characters || []).map((character) => [character.id, character.name]));
  return ids.map((id) => byId.get(id) || id);
}

function queueSettingsSummary(state, uiState, currentCharacterId) {
  const explicitIds = queueCharacterIdsExplicit(state, uiState);
  const runtimeIds = validQueueCharacterIds(state, uiState, currentCharacterId);
  if (!uiState.queue_prompt_wildcard && !uiState.queue_character_wildcard) {
    return "Queue wildcarding is off. Queued jobs use the selected character and selected prompt preset.";
  }

  const lines = [];
  if (uiState.queue_character_wildcard) {
    if (explicitIds.length) {
      lines.push(`Character chunks: ${characterNamesForIds(state, runtimeIds).join(" -> ")}. The ComfyUI queue uses up to ${runtimeIds.length} contiguous block${runtimeIds.length === 1 ? "" : "s"} depending on queued job count.`);
    } else {
      lines.push("Character chunks are on, but no chunk characters are checked. Runtime falls back to the currently selected character.");
    }
  } else {
    lines.push("Characters: selected character only.");
  }

  lines.push(uiState.queue_prompt_wildcard
    ? "Prompts: each queued job randomly selects one saved prompt preset from the active character."
    : "Prompts: selected prompt preset only.");
  return lines.join(" ");
}

function renderCharacterTile(node, state, uiState, character, selectedId, selectedPromptId = "") {
  const queueIds = queueCharacterIdsExplicit(state, uiState);
  const queueIndex = queueIds.indexOf(character.id);
  const isSelected = character.id === selectedId;
  const isQueued = queueIndex >= 0;
  const isActiveQueueChunk = Boolean(uiState.queue_character_wildcard && isQueued);

  const tile = document.createElement("div");
  tile.tabIndex = 0;
  tile.role = "button";
  tile.dataset.libraryItem = "character";
  tile.dataset.characterId = character.id;
  tile.dataset.search = librarySearchText(character);
  tile.setAttribute("aria-label", character.name);
  if (isSelected) tile.setAttribute("aria-current", "true");
  tile.className = `dsm-character-tile${isSelected ? " selected" : ""}${isActiveQueueChunk ? " queued" : ""}${isQueued && !isActiveQueueChunk ? " prepared" : ""}`;

  const thumb = document.createElement("div");
  thumb.className = "dsm-thumb";
  const url = thumbnailUrl(character.thumbnail);
  if (url) {
    const img = document.createElement("img");
    img.src = url;
    img.alt = character.name;
    img.loading = "lazy";
    img.decoding = "async";
    thumb.appendChild(img);
  } else {
    thumb.textContent = character.name.trim().slice(0, 2).toUpperCase() || "?";
  }

  const name = document.createElement("div");
  name.className = "dsm-character-name";
  name.textContent = character.name;
  name.title = character.name;

  const meta = document.createElement("div");
  meta.className = "dsm-muted";
  const stacks = getCharacterLoaderStacks(character);
  const rowCount = stacks.reduce((sum, stack) => sum + loaderStackActiveRowCount(stack), 0);
  meta.textContent = `${stacks.length} loader${stacks.length === 1 ? "" : "s"} · ${rowCount} LoRA · ${character.prompts.length} preset${character.prompts.length === 1 ? "" : "s"}`;

  const queueRow = document.createElement("label");
  queueRow.className = "dsm-character-queue";
  const queueCheckbox = makeCheckbox(isQueued, (checked) => {
    const current = getRenderableState(node);
    const ids = toggleQueueCharacterId(current.state, current.uiState, character.id, checked);
    const nextUiState = {
      ...current.uiState,
      queue_character_ids: ids,
      queue_character_wildcard: checked ? true : current.uiState.queue_character_wildcard,
    };
    const selected = ensureSelection(node, current.state);
    updateState(node, current.state, nextUiState, {
      characterId: selected.character.id,
      promptId: selected.prompt.id,
      status: queueSettingsSummary(current.state, nextUiState, selected.character.id),
    });
  });
  queueRow.addEventListener("click", (event) => event.stopPropagation());
  queueRow.addEventListener("mousedown", (event) => event.stopPropagation());
  queueRow.addEventListener("keydown", (event) => event.stopPropagation());
  const queueLabel = document.createElement("span");
  queueLabel.textContent = isQueued ? (uiState.queue_character_wildcard ? `Chunk ${queueIndex + 1}` : "Prepared") : "Use in chunks";
  queueRow.append(queueCheckbox, queueLabel);

  tile.append(thumb, name, meta, queueRow);

  const selectCharacter = () => {
    const current = getRenderableState(node);
    const currentSelection = ensureSelection(node, current.state);
    const nextCharacter = current.state.characters.find((item) => item.id === character.id) || currentSelection.character;
    const promptId = nextCharacter.id === currentSelection.character.id && nextCharacter.prompts.some((item) => item.id === currentSelection.prompt.id)
      ? currentSelection.prompt.id
      : nextCharacter.prompts[0]?.id || "";
    updateState(node, current.state, current.uiState, {
      characterId: nextCharacter.id,
      promptId,
      syncLoaders: true,
      status: `Editing ${nextCharacter.name}. Connected DoRA loaders were synchronized.`,
    });
  };
  tile.addEventListener("click", selectCharacter);
  tile.addEventListener("keydown", (event) => {
    if (event.target !== tile) return;
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    selectCharacter();
  });
  return tile;
}

function characterLibrarySearchBase(character) {
  const stacks = normalizeLoaderStacks(character);
  const loraNames = stacks.flatMap((stack) => (stack.loras || []).map((row) => row.name));
  return [character.name, ...loraNames]
    .filter(Boolean)
    .join(" ")
    .normalize("NFKD")
    .toLocaleLowerCase();
}

function librarySearchText(character, prompt = null) {
  const base = characterLibrarySearchBase(character);
  const promptNames = prompt
    ? [prompt.name, prompt.fileimage_prefix]
    : (character.prompts || []).flatMap((item) => [item.name, item.fileimage_prefix]);
  return [base, ...promptNames]
    .filter(Boolean)
    .join(" ")
    .normalize("NFKD")
    .toLocaleLowerCase();
}

function renderPresetTile(node, character, prompt, selectedCharacterId, selectedPromptId, searchText = "") {
  const isSelected = character.id === selectedCharacterId && prompt.id === selectedPromptId;
  const tile = document.createElement("div");
  tile.tabIndex = 0;
  tile.role = "button";
  tile.dataset.libraryItem = "preset";
  tile.dataset.characterId = character.id;
  tile.dataset.promptId = prompt.id;
  tile.dataset.search = searchText || librarySearchText(character, prompt);
  tile.className = `dsm-preset-tile${isSelected ? " selected" : ""}`;
  tile.setAttribute("aria-label", prompt.name);
  if (isSelected) tile.setAttribute("aria-current", "true");

  const thumb = document.createElement("div");
  thumb.className = "dsm-preset-thumb";
  const url = thumbnailUrl(prompt.reference_image) || thumbnailUrl(character.thumbnail);
  if (url) {
    const img = document.createElement("img");
    img.src = url;
    img.alt = prompt.name;
    img.loading = "lazy";
    img.decoding = "async";
    thumb.appendChild(img);
  } else {
    thumb.textContent = prompt.name.trim().slice(0, 2).toUpperCase() || "?";
  }

  const body = document.createElement("div");
  body.className = "dsm-preset-body";
  const name = document.createElement("div");
  name.className = "dsm-preset-name";
  name.textContent = prompt.name;
  name.title = prompt.name;
  const meta = document.createElement("div");
  meta.className = "dsm-muted dsm-preset-meta";
  const textBoxCount = normalizePromptTextBoxes(prompt).length;
  meta.textContent = `${textBoxCount} text box${textBoxCount === 1 ? "" : "es"}`;
  body.append(name, meta);
  tile.append(thumb, body);

  const selectPreset = () => {
    const current = getRenderableState(node);
    const nextCharacter = current.state.characters.find((item) => item.id === character.id);
    const nextPrompt = nextCharacter?.prompts.find((item) => item.id === prompt.id);
    if (!nextCharacter || !nextPrompt) return;
    updateState(node, current.state, current.uiState, {
      characterId: character.id,
      promptId: prompt.id,
      status: `Selected ${nextPrompt.name}. Use Load/Apply to push it into graph nodes.`,
    });
  };
  tile.addEventListener("click", selectPreset);
  tile.addEventListener("keydown", (event) => {
    if (event.target !== tile || (event.key !== "Enter" && event.key !== " ")) return;
    event.preventDefault();
    selectPreset();
  });
  return tile;
}

function normalizeLibraryQuery(value) {
  return String(value ?? "").normalize("NFKD").trim().toLocaleLowerCase();
}

function applyLibraryFilter(library, query) {
  if (!library) return;
  const terms = normalizeLibraryQuery(query).split(/\s+/g).filter(Boolean);
  const items = [...library.querySelectorAll("[data-library-item]")];
  let visible = 0;
  for (const item of items) {
    const haystack = item.dataset.search || "";
    const matches = terms.every((term) => haystack.includes(term));
    item.hidden = !matches;
    if (matches) visible += 1;
  }
  const count = library.querySelector("[data-library-count]");
  if (count) {
    const noun = library.dataset.libraryMode === "characters" ? "character" : "preset";
    count.textContent = `${visible} of ${items.length} ${noun}${items.length === 1 ? "" : "s"}`;
  }
  const empty = library.querySelector("[data-library-empty]");
  if (empty) empty.hidden = visible !== 0;
}

function rememberLibraryScroll(node, element, key) {
  const ctx = node.__dsm;
  if (!ctx || !element) return;
  ctx.scrollPositions = ctx.scrollPositions || {};
  element.addEventListener("scroll", () => {
    if (!element.isConnected) return;
    ctx.scrollPositions[key] = element.scrollTop;
  }, { passive: true });
  requestAnimationFrame(() => {
    if (!element.isConnected) return;
    element.scrollTop = Number(ctx.scrollPositions[key] || 0);
    if (ctx.focusLibrarySelection) {
      ctx.focusLibrarySelection = false;
      element.querySelector('[aria-current="true"]:not([hidden])')?.scrollIntoView?.({ block: "nearest" });
    }
  });
}

function renderHeader(node, state, uiState, character, prompt) {
  const section = document.createElement("div");
  section.className = "dsm-section dsm-global-header";

  const toolbar = document.createElement("div");
  toolbar.className = "dsm-toolbar dsm-global-toolbar";
  const heading = document.createElement("div");
  heading.className = "dsm-heading";
  const title = document.createElement("div");
  title.className = "dsm-title";
  title.textContent = "State Manager";
  const selection = document.createElement("div");
  selection.className = "dsm-selection-path";
  selection.textContent = prompt.name;
  selection.title = selection.textContent;
  heading.append(title, selection);

  const importInput = document.createElement("input");
  importInput.type = "file";
  importInput.accept = "application/json,.json";
  importInput.style.display = "none";
  importInput.addEventListener("change", async () => {
    const file = importInput.files?.[0];
    if (!file) return;
    try {
      await importStateJsonFile(node, file);
    } catch (err) {
      setStatus(node, `Import failed: ${err?.message || err}`);
    } finally {
      importInput.value = "";
    }
  });

  const saveConnected = makeButton("Save connected", () => {
    const changes = saveConnectedState(node, character, prompt);
    updateState(node, state, uiState, {
      characterId: character.id,
      promptId: prompt.id,
      status: changes.length ? `Saved ${changes.join(", ")} from connected nodes.` : "No connected downstream nodes had capturable state.",
    });
  }, "Capture current values from nodes connected to this manager's outputs");
  saveConnected.classList.add("dsm-primary");

  const loadConnected = makeButton("Load connected", () => {
    const changes = applyConnectedState(node, character, prompt);
    updateState(node, state, uiState, {
      characterId: character.id,
      promptId: prompt.id,
      status: changes.length ? `Loaded ${changes.join(", ")} into connected nodes.` : "No connected downstream nodes accepted this state.",
    });
  }, "Push the selected character/preset into nodes connected to this manager's outputs");
  loadConnected.classList.add("dsm-primary");

  // Run the existing full capture only after the narrow write has settled.
  saveConnected.addEventListener("click", async event => {
    if (!boxDrafts.size) return;
    event.stopImmediatePropagation();
    try {
      const relevant = new Set(getControlledNodes(node).filter(isStateTextNode)
        .map(n=>boxOwner(n,node)?.key).filter(Boolean));
      await flushBoxes(relevant);
      const current = getCurrentState(node);
      const selected = ensureSelection(node, current.state);
      if (selected.character.id !== character.id || selected.prompt.id !== prompt.id || !node.graph) return;
      ({state, uiState} = current);
      ({character, prompt} = selected);
      saveConnected.click();
    } catch (error) {
      setStatus(node, error.message);
    }
  }, true);

  toolbar.append(
    heading,
    saveConnected,
    loadConnected,
    makeButton("Save selected", () => {
      const changes = saveSelectedState(node, character, prompt);
      updateState(node, state, uiState, {
        characterId: character.id,
        promptId: prompt.id,
        status: changes.length ? `Saved ${changes.join(", ")} from selected nodes.` : "Select a loader, text, seed, or settings node first.",
      });
    }, "Capture selected graph nodes into the current character/preset"),
    makeButton("Apply selected", () => {
      const changes = applySelectedState(node, character, prompt);
      updateState(node, state, uiState, {
        characterId: character.id,
        promptId: prompt.id,
        status: changes.length ? `Applied ${changes.join(", ")} to selected nodes.` : "Selected nodes did not match this state.",
      });
    }, "Apply the current character/preset to selected graph nodes"),
    makeButton("Export character", async () => {
      try {
        if (character.id === "default_character" || character.__dsm_ephemeral) {
          throw new Error("The built-in or missing placeholder is not a persistent character.");
        }
        await exportCharacterJson(character.id);
        setStatus(node, "Exported the selected character.");
      } catch (err) {
        setStatus(node, `Character export failed: ${err?.message || err}`);
      }
    }, "Download only the selected character and its prompts"),
    makeButton("Export library", async () => {
      try {
        await exportLibraryJson();
        setStatus(node, "Exported the complete State Manager library.");
      } catch (err) {
        setStatus(node, `Library export failed: ${err?.message || err}`);
      }
    }, "Download the complete persistent State Manager library"),
    makeButton("Import", () => importInput.click(), "Import a character or State Manager library JSON"),
    makeButton("Reload library", async () => {
      try {
        await reloadStateLibrary(node);
      } catch (err) {
        setStatus(node, `Library reload failed: ${err?.message || err}`);
      }
    }, "Discard unsaved stale edits and reload persistent storage")
  );

  section.append(toolbar, importInput);
  return section;
}

function renderLibrary(node, state, uiState, character, prompt) {
  const ctx = node.__dsm;
  const mode = ctx.libraryMode === "characters" ? "characters" : "presets";
  const section = document.createElement("section");
  section.className = "dsm-section dsm-library";
  section.dataset.libraryMode = mode;

  const header = document.createElement("div");
  header.className = "dsm-library-header";
  const titleGroup = document.createElement("div");
  titleGroup.className = "dsm-library-title-group";
  const title = document.createElement("div");
  title.className = "dsm-section-title";
  title.textContent = "State library";
  const count = document.createElement("div");
  count.className = "dsm-library-count";
  count.dataset.libraryCount = "";
  titleGroup.append(title, count);

  const modes = document.createElement("div");
  modes.className = "dsm-tabs dsm-library-tabs";
  for (const [value, label] of [["presets", "All presets"], ["characters", "Characters"]]) {
    const button = makeButton(label, () => {
      ctx.libraryMode = value;
      scheduleRender(node);
    });
    if (mode === value) button.classList.add("selected");
    modes.appendChild(button);
  }
  header.append(titleGroup, modes);

  const search = document.createElement("input");
  search.type = "search";
  search.className = "dsm-library-search";
  search.placeholder = mode === "presets"
    ? "Search presets, characters, filename prefixes, or LoRAs…"
    : "Search characters, presets, or LoRAs…";
  search.value = ctx.searchQuery || "";
  search.autocomplete = "off";
  search.spellcheck = false;
  search.addEventListener("input", () => {
    ctx.searchQuery = search.value;
    applyLibraryFilter(section, search.value);
  });
  search.addEventListener("keydown", (event) => event.stopPropagation());

  const grid = document.createElement("div");
  grid.className = mode === "presets" ? "dsm-library-grid dsm-preset-grid" : "dsm-library-grid dsm-character-grid";
  grid.dataset.scrollKey = mode;
  const fragment = document.createDocumentFragment();
  if (mode === "presets") {
    for (const item of state.characters) {
      const characterSearch = characterLibrarySearchBase(item);
      for (const itemPrompt of item.prompts) {
        const presetSearch = `${characterSearch} ${String(itemPrompt.name || "")} ${String(itemPrompt.fileimage_prefix || "")}`
          .normalize("NFKD")
          .toLocaleLowerCase();
        fragment.appendChild(renderPresetTile(node, item, itemPrompt, character.id, prompt.id, presetSearch));
      }
    }
  } else {
    for (const item of state.characters) {
      fragment.appendChild(renderCharacterTile(node, state, uiState, item, character.id, prompt.id));
    }
  }
  grid.appendChild(fragment);

  const empty = document.createElement("div");
  empty.className = "dsm-library-empty";
  empty.dataset.libraryEmpty = "";
  empty.textContent = "No saved states match this search.";
  grid.appendChild(empty);

  const controls = document.createElement("div");
  controls.className = "dsm-toolbar dsm-library-actions";
  const currentLibrarySelection = () => {
    const current = getRenderableState(node);
    const selected = ensureSelection(node, current.state);
    return { ...current, ...selected };
  };
  if (mode === "presets") {
    controls.append(
      makeButton("New preset", () => {
        const current = currentLibrarySelection();
        const next = defaultPrompt(current.prompt.name);
        next.id = makeId("prompt");
        current.character.prompts.push(next);
        ctx.focusLibrarySelection = true;
        updateState(node, current.state, current.uiState, { characterId: current.character.id, promptId: next.id, status: `Created preset for ${current.character.name}.` });
      }),
      makeButton("Duplicate preset", () => {
        const current = currentLibrarySelection();
        const copy = { ...structuredCloneCompat(current.prompt), id: makeId("prompt"), name: `${current.prompt.name} Copy` };
        current.character.prompts.push(copy);
        ctx.focusLibrarySelection = true;
        updateState(node, current.state, current.uiState, { characterId: current.character.id, promptId: copy.id, status: "Duplicated prompt preset." });
      }),
      makeButton("Delete preset", () => {
        const current = currentLibrarySelection();
        const result = deletePromptPreset(current.state, current.character.id, current.prompt.id);
        if (!result.deleted) {
          updateState(node, result.state, current.uiState, {
            characterId: result.characterId,
            promptId: result.promptId,
            status: "The selected prompt preset was already unavailable; selected the nearest saved preset.",
            persist: false,
          });
          return;
        }
        const status = result.removedCharacter
          ? "Deleted prompt preset and its now-empty character."
          : "Deleted prompt preset.";
        updateState(node, result.state, current.uiState, { characterId: result.characterId, promptId: result.promptId, status });
      })
    );
  } else {
    controls.append(
      makeButton("New character", () => {
        const current = currentLibrarySelection();
        const next = defaultCharacter();
        next.id = makeId("character");
        next.name = `Character ${current.state.characters.length + 1}`;
        next.prompts[0].id = makeId("prompt");
        next.prompts[0].name = next.name;
        current.state.characters.push(next);
        ctx.focusLibrarySelection = true;
        updateState(node, current.state, current.uiState, { characterId: next.id, promptId: next.prompts[0].id, status: "Created character." });
      }),
      makeButton("Duplicate character", () => {
        const current = currentLibrarySelection();
        const copy = structuredCloneCompat(current.character);
        copy.id = makeId("character");
        copy.name = `${copy.name} Copy`;
        copy.prompts = copy.prompts.map((item) => ({ ...item, id: makeId("prompt"), name: `${item.name} Copy` }));
        current.state.characters.push(copy);
        ctx.focusLibrarySelection = true;
        updateState(node, current.state, current.uiState, { characterId: copy.id, promptId: copy.prompts[0]?.id || "", status: "Duplicated character." });
      }),
      makeButton("Delete character", () => {
        const current = currentLibrarySelection();
        const result = deleteStateCharacter(current.state, current.character.id);
        if (!result.deleted) {
          updateState(node, result.state, current.uiState, {
            characterId: result.characterId,
            promptId: result.promptId,
            status: "The selected character was already unavailable; selected the nearest saved character.",
            persist: false,
          });
          return;
        }
        updateState(node, result.state, current.uiState, { characterId: result.characterId, promptId: result.promptId, status: "Deleted character." });
      })
    );
  }

  section.append(header, search, grid, controls);
  applyLibraryFilter(section, ctx.searchQuery || "");
  rememberLibraryScroll(node, grid, mode);
  return section;
}

function renderQueuePanelContent(section, node, state, uiState, character, prompt) {
  const queueRows = document.createElement("div");
  queueRows.className = "dsm-queue-options";
  queueRows.append(
    makeInlineCheckbox(
      "Random prompt preset per queued image",
      uiState.queue_prompt_wildcard,
      (checked) => {
        const nextUiState = { ...uiState, queue_prompt_wildcard: checked };
        updateState(node, state, nextUiState, { characterId: character.id, promptId: prompt.id, status: queueSettingsSummary(state, nextUiState, character.id) });
      },
      "Each queued job samples one saved prompt preset from the active character."
    ),
    makeInlineCheckbox(
      "Split queued images into contiguous character chunks",
      uiState.queue_character_wildcard,
      (checked) => {
        const ids = queueCharacterIdsExplicit(state, uiState);
        const nextUiState = {
          ...uiState,
          queue_character_wildcard: checked,
          queue_character_ids: checked && !ids.length ? [character.id] : ids,
        };
        updateState(node, state, nextUiState, { characterId: character.id, promptId: prompt.id, status: queueSettingsSummary(state, nextUiState, character.id) });
      },
      "Choose the participating characters below."
    )
  );

  const picker = document.createElement("div");
  picker.className = "dsm-queue-character-picker";
  const queueIds = queueCharacterIdsExplicit(state, uiState);
  for (const item of state.characters) {
    const row = document.createElement("label");
    row.className = "dsm-queue-character-row";
    const checked = queueIds.includes(item.id);
    const checkbox = makeCheckbox(checked, (enabled) => {
      const ids = toggleQueueCharacterId(state, uiState, item.id, enabled);
      const nextUiState = {
        ...uiState,
        queue_character_ids: ids,
        queue_character_wildcard: enabled ? true : uiState.queue_character_wildcard,
      };
      updateState(node, state, nextUiState, { characterId: character.id, promptId: prompt.id, status: queueSettingsSummary(state, nextUiState, character.id) });
    });
    const name = document.createElement("span");
    name.textContent = item.name;
    const order = document.createElement("small");
    const index = queueIds.indexOf(item.id);
    order.textContent = index >= 0 ? `Chunk ${index + 1}` : "";
    row.append(checkbox, name, order);
    picker.appendChild(row);
  }

  const actions = document.createElement("div");
  actions.className = "dsm-toolbar";
  actions.append(
    makeButton("Use current character", () => {
      const nextUiState = { ...uiState, queue_character_wildcard: true, queue_character_ids: [character.id] };
      updateState(node, state, nextUiState, { characterId: character.id, promptId: prompt.id, status: queueSettingsSummary(state, nextUiState, character.id) });
    }),
    makeButton("Use all characters", () => {
      const nextUiState = { ...uiState, queue_character_wildcard: true, queue_character_ids: state.characters.map((item) => item.id) };
      updateState(node, state, nextUiState, { characterId: character.id, promptId: prompt.id, status: queueSettingsSummary(state, nextUiState, character.id) });
    }),
    makeButton("Clear", () => {
      const nextUiState = { ...uiState, queue_character_wildcard: false, queue_character_ids: [] };
      updateState(node, state, nextUiState, { characterId: character.id, promptId: prompt.id, status: queueSettingsSummary(state, nextUiState, character.id) });
    })
  );

  const summary = document.createElement("div");
  summary.className = "dsm-queue-summary";
  summary.textContent = queueSettingsSummary(state, uiState, character.id);
  section.append(queueRows, labelledControl("Character chunks", picker), actions, summary);
}

function renderCharacterPanel(node, state, uiState, character) {
  const section = document.createElement("div");
  section.className = "dsm-section dsm-panel";
  const title = document.createElement("div");
  title.className = "dsm-section-title";
  title.textContent = "Selected character";

  const nameInput = makeInput(character.name, (value) => {
    character.name = value.trim() || character.name;
    updateState(node, state, uiState, { characterId: character.id, render: true });
  });

  const preview = document.createElement("div");
  preview.className = "dsm-large-thumb";
  const url = thumbnailUrl(character.thumbnail);
  if (url) {
    const img = document.createElement("img");
    img.src = url;
    img.alt = character.name;
    preview.appendChild(img);
  } else {
    preview.textContent = "Drop thumbnail here";
  }

  const fileInput = document.createElement("input");
  fileInput.type = "file";
  fileInput.accept = "image/*";
  fileInput.style.display = "none";
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    try {
      character.thumbnail = await uploadThumbnailFile(file);
      updateState(node, state, uiState, { characterId: character.id, status: "Thumbnail uploaded." });
    } catch (err) {
      setStatus(node, `Thumbnail upload failed: ${err?.message || err}`);
    } finally {
      fileInput.value = "";
    }
  });
  preview.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    fileInput.click();
  });
  preview.addEventListener("dragenter", (event) => {
    stopComfyFileDropEvent(event);
    preview.classList.add("dragging");
  }, true);
  preview.addEventListener("dragover", (event) => {
    stopComfyFileDropEvent(event);
    preview.classList.add("dragging");
  }, true);
  preview.addEventListener("dragleave", (event) => {
    event.stopPropagation();
    preview.classList.remove("dragging");
  }, true);
  preview.addEventListener("drop", async (event) => {
    stopComfyFileDropEvent(event);
    preview.classList.remove("dragging");
    const file = [...(event.dataTransfer?.files || [])].find((candidate) => candidate.type.startsWith("image/"));
    if (!file) return;
    try {
      character.thumbnail = await uploadThumbnailFile(file);
      updateState(node, state, uiState, { characterId: character.id, status: "Original character image uploaded. UI preview is CSS-scaled only; backend image output loads the original file." });
    } catch (err) {
      setStatus(node, `Thumbnail upload failed: ${err?.message || err}`);
    }
  }, true);

  const loraSummary = document.createElement("div");
  loraSummary.className = "dsm-lora-summary";
  const stackLines = getCharacterLoaderStacks(character).flatMap((stack) => {
    const activeRows = (stack.loras || []).filter((row) => row.enabled && row.name && row.name !== "None");
    if (!activeRows.length) return [`[${stack.slot}] ${stack.label}: empty`];
    return [`[${stack.slot}] ${stack.label}`, ...activeRows.map((row) => `  ${row.name} (${row.strength_model}/${row.strength_clip})`)];
  });
  loraSummary.textContent = stackLines.length ? stackLines.join("\n") : "No saved LoRA stack for this character.";

  const thumbnailButtons = document.createElement("div");
  thumbnailButtons.className = "dsm-toolbar";
  thumbnailButtons.append(
    makeButton("Choose thumbnail", () => fileInput.click()),
    makeButton("Clear", () => {
      character.thumbnail = {};
      updateState(node, state, uiState, { characterId: character.id, status: "Thumbnail cleared." });
    })
  );

  const imageNote = document.createElement("div");
  imageNote.className = "dsm-muted";
  imageNote.textContent = "The State Manager image output loads the original uploaded file, not the CSS-scaled preview.";

  section.append(title, labelledControl("Shared group name (all states)", nameInput), preview, fileInput, thumbnailButtons, imageNote, labelledControl("Saved LoRA stacks", loraSummary));
  return section;
}

function renderPromptPanel(node, state, uiState, character, prompt) {
  const section = document.createElement("div");
  section.className = "dsm-section dsm-panel dsm-editor";

  const tabs = document.createElement("div");
  tabs.className = "dsm-tabs";
  for (const [panel, label] of [
    ["prompts", "Preset"],
    ["character", "Character"],
    ["loras", "LoRA stacks"],
    ["settings", "Settings"],
    ["queue", "Queue"],
  ]) {
    const btn = makeButton(label, () => setPanel(node, panel));
    if (uiState.panel === panel) btn.classList.add("selected");
    tabs.appendChild(btn);
  }
  section.appendChild(tabs);

  if (uiState.panel === "character") {
    const characterPanel = renderCharacterPanel(node, state, uiState, character);
    characterPanel.className = "dsm-editor-content";
    section.appendChild(characterPanel);
  } else if (uiState.panel === "loras") {
    renderLoraPanelContent(section, node, state, uiState, character, prompt);
  } else if (uiState.panel === "settings") {
    renderSettingsPanelContent(section, node, state, uiState, character, prompt);
  } else if (uiState.panel === "queue") {
    renderQueuePanelContent(section, node, state, uiState, character, prompt);
  } else {
    renderPromptPanelContent(section, node, state, uiState, character, prompt);
  }

  if (uiState.status) {
    const status = document.createElement("div");
    status.className = "dsm-status";
    status.textContent = uiState.status;
    section.appendChild(status);
  }
  return section;
}

function renderPromptPanelContent(section, node, state, uiState, character, prompt) {
  const header = document.createElement("div");
  header.className = "dsm-toolbar";
  const select = makeSelect(character.prompts.map((p) => ({ value: p.id, label: p.name })), prompt.id, (id) => {
    updateState(node, state, uiState, { characterId: character.id, promptId: id, status: "Selected prompt preset. Use Load/Apply to push it into graph nodes." });
  });
  select.className = "dsm-flex";
  header.append(
    select,
    makeButton("New", () => {
      const p = defaultPrompt(prompt.name);
      p.id = makeId("prompt");
      character.prompts.push(p);
      updateState(node, state, uiState, { characterId: character.id, promptId: p.id, status: "Created prompt preset." });
    }),
    makeButton("Duplicate", () => {
      const copy = { ...structuredCloneCompat(prompt), id: makeId("prompt"), name: `${prompt.name} Copy` };
      character.prompts.push(copy);
      updateState(node, state, uiState, { characterId: character.id, promptId: copy.id, status: "Duplicated prompt preset." });
    }),
    makeButton("Delete", () => {
      const result = deletePromptPreset(state, character.id, prompt.id);
      if (!result.deleted) {
        updateState(node, result.state, uiState, {
          characterId: result.characterId,
          promptId: result.promptId,
          status: "The selected prompt preset was already unavailable; selected the nearest saved preset.",
          persist: false,
        });
        return;
      }
      const status = result.removedCharacter
        ? "Deleted prompt preset and its now-empty character."
        : "Deleted prompt preset.";
      updateState(node, result.state, uiState, { characterId: result.characterId, promptId: result.promptId, status });
    })
  );

  const name = makeInput(prompt.name, (value) => {
    const current = getRenderableState(node);
    const nextState = updatePromptName(current.state, character.id, prompt.id, value);
    updateState(node, nextState, current.uiState, { characterId: character.id, promptId: prompt.id });
  });

  const positive = makeTextarea(getPromptText(prompt, "positive", "default"), (value) => {
    setPromptTextBox(prompt, "positive", "default", value, "Default positive");
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, render: false });
  }, { placeholder: "Positive prompt template. Wildcards stay here and expand downstream." });

  const negative = makeTextarea(getPromptText(prompt, "negative", "default"), (value) => {
    setPromptTextBox(prompt, "negative", "default", value, "Default negative");
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, render: false });
  }, { placeholder: "Negative prompt template. Wildcards stay here and expand downstream." });

  const fileimagePrefix = makeInput(prompt.fileimage_prefix ?? "", (value) => {
    prompt.fileimage_prefix = String(value ?? "").trim();
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id });
  }, { placeholder: "e.g. jl_dryfs2/AIM" });

  const referencePreview = document.createElement("div");
  referencePreview.className = "dsm-large-thumb";
  const referenceUrl = thumbnailUrl(prompt.reference_image);
  if (referenceUrl) {
    const img = document.createElement("img");
    img.src = referenceUrl;
    img.alt = `${prompt.name || "Prompt"} reference`;
    referencePreview.appendChild(img);
  } else {
    referencePreview.textContent = "Drop prompt reference image here";
  }

  const referenceInput = document.createElement("input");
  referenceInput.type = "file";
  referenceInput.accept = "image/*";
  referenceInput.style.display = "none";
  referenceInput.addEventListener("change", async () => {
    const file = referenceInput.files?.[0];
    if (!file) return;
    try {
      prompt.reference_image = await uploadThumbnailFile(file);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: "Prompt reference image uploaded." });
    } catch (err) {
      setStatus(node, `Prompt reference upload failed: ${err?.message || err}`);
    } finally {
      referenceInput.value = "";
    }
  });
  referencePreview.addEventListener("click", (event) => {
    event.preventDefault();
    event.stopPropagation();
    referenceInput.click();
  });
  referencePreview.addEventListener("dragenter", (event) => {
    stopComfyFileDropEvent(event);
    referencePreview.classList.add("dragging");
  }, true);
  referencePreview.addEventListener("dragover", (event) => {
    stopComfyFileDropEvent(event);
    referencePreview.classList.add("dragging");
  }, true);
  referencePreview.addEventListener("dragleave", (event) => {
    event.stopPropagation();
    referencePreview.classList.remove("dragging");
  }, true);
  referencePreview.addEventListener("drop", async (event) => {
    stopComfyFileDropEvent(event);
    referencePreview.classList.remove("dragging");
    const file = [...(event.dataTransfer?.files || [])].find((candidate) => candidate.type.startsWith("image/"));
    if (!file) return;
    try {
      prompt.reference_image = await uploadThumbnailFile(file);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: "Prompt reference image uploaded." });
    } catch (err) {
      setStatus(node, `Prompt reference upload failed: ${err?.message || err}`);
    }
  }, true);

  const referenceButtons = document.createElement("div");
  referenceButtons.className = "dsm-toolbar";
  referenceButtons.append(
    makeButton("Choose prompt image", () => referenceInput.click()),
    makeButton("Clear", () => {
      prompt.reference_image = {};
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: "Prompt reference image cleared. Character image fallback will be used." });
    })
  );

  const referenceNote = document.createElement("div");
  referenceNote.className = "dsm-muted";
  referenceNote.textContent = "The image output uses this prompt reference first, then falls back to the character thumbnail.";

  const textBoxToolbar = document.createElement("div");
  textBoxToolbar.className = "dsm-toolbar";
  textBoxToolbar.append(
    makeButton("Add positive box", () => {
      const slot = normalizeTextSlot(`positive_${normalizePromptTextBoxes(prompt).filter((box) => box.role === "positive").length + 1}`);
      setPromptTextBox(prompt, "positive", slot, "", `Positive ${slot}`);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: `Added positive text box ${slot}. Match this slot on a State Manager Text Box node.` });
    }),
    makeButton("Add negative box", () => {
      const slot = normalizeTextSlot(`negative_${normalizePromptTextBoxes(prompt).filter((box) => box.role === "negative").length + 1}`);
      setPromptTextBox(prompt, "negative", slot, "", `Negative ${slot}`);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: `Added negative text box ${slot}. Match this slot on a State Manager Text Box node.` });
    })
  );

  const textBoxNote = document.createElement("div");
  textBoxNote.className = "dsm-muted";
  textBoxNote.textContent = "Additional prompt boxes are matched by Role + State slot. Use unique slots, e.g. main, detailer, refiner, upscale.";

  const boxes = normalizePromptTextBoxes(prompt);
  const savedTextBoxes = document.createElement("div");
  savedTextBoxes.className = "dsm-stack-box";
  for (const [index, box] of boxes.entries()) {
    const row = document.createElement("div");
    row.className = "dsm-prompt-box";
    const role = makeSelect(TEXT_BOX_ROLE_CHOICES, box.role, (value) => {
      box.role = normalizeTextRole(value, box.role);
      prompt.text_boxes = boxes;
      syncPromptTextMirror(prompt);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id });
    });
    const slot = makeInput(box.slot, (value) => {
      const oldSlot = box.slot;
      box.slot = normalizeTextSlot(value, oldSlot || `text_${index + 1}`);
      prompt.text_boxes = boxes;
      syncPromptTextMirror(prompt);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: `Renamed text slot ${oldSlot} -> ${box.slot}. Update the matching State Manager Text Box node too.` });
    });
    const label = makeInput(box.label, (value) => {
      box.label = String(value || `${box.role} ${box.slot}`).trim() || `${box.role} ${box.slot}`;
      prompt.text_boxes = boxes;
      syncPromptTextMirror(prompt);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id });
    });
    const text = makeTextarea(box.text, (value) => {
      box.text = value;
      prompt.text_boxes = boxes;
      syncPromptTextMirror(prompt);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, render: false });
    }, { placeholder: `${box.role} text for slot ${box.slot}` });
    row.append(
      labelledControl("Role", role),
      labelledControl("State slot", slot),
      labelledControl("Label", label),
      makeButton("Delete", () => {
        if (boxes.length <= 1) {
          setStatus(node, "At least one prompt text box must remain.");
          return;
        }
        boxes.splice(index, 1);
        prompt.text_boxes = boxes;
        syncPromptTextMirror(prompt);
        updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: `Deleted text box ${box.role}/${box.slot}.` });
      }),
      labelledControl("Text", text),
      promptDocumentEditor(node, box)
    );
    savedTextBoxes.appendChild(row);
  }

  section.append(
    header,
    labelledControl("Character name", name),
    labelledControl("fileimage_prefix", fileimagePrefix),
    referencePreview,
    referenceInput,
    referenceButtons,
    referenceNote,
    labelledControl("Default positive template", positive),
    labelledControl("Default negative template", negative),
    textBoxToolbar,
    textBoxNote,
    labelledControl("Saved prompt text boxes", savedTextBoxes)
  );
}

function renderLoraStackEditor(section, node, state, uiState, character, prompt, stack, stackIndex) {
  const box = document.createElement("div");
  box.className = "dsm-stack-box";

  const title = document.createElement("div");
  title.className = "dsm-toolbar";
  const slot = makeInput(stack.slot, (value) => {
    const oldSlot = stack.slot;
    stack.slot = normalizeLoaderSlot(value, oldSlot || `loader_${stackIndex + 1}`);
    if (stack.slot !== oldSlot) syncLegacyLoaderMirror(character);
    updateState(node, state, uiState, {
      characterId: character.id,
      promptId: prompt.id,
      renameLoaderSlotFrom: oldSlot,
      syncLoaderSlot: stack.slot,
      status: `Renamed loader slot ${oldSlot} -> ${stack.slot} and synchronized the matching DoRA loader.`,
    });
  });
  const label = makeInput(stack.label, (value) => {
    stack.label = String(value || stack.slot).trim() || stack.slot;
    syncLegacyLoaderMirror(character);
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id });
  });
  title.append(
    labelledControl("Slot", slot),
    labelledControl("Label", label),
    makeButton("Add row", () => {
      stack.loras.push({ enabled: true, name: "None", strength_model: 1.0, strength_clip: 1.0 });
      syncLegacyLoaderMirror(character);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: stack.slot, status: `Added LoRA row to ${stack.slot}.` });
    }),
    makeButton("Delete stack", () => {
      const stacks = getCharacterLoaderStacks(character);
      if (stacks.length <= 1) {
        setStatus(node, "At least one loader stack must remain.");
        return;
      }
      const idx = stacks.findIndex((candidate) => normalizeLoaderSlot(candidate.slot, "default") === normalizeLoaderSlot(stack.slot, "default"));
      if (idx >= 0) stacks.splice(idx, 1);
      syncLegacyLoaderMirror(character);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: `Deleted loader stack ${stack.slot}.` });
    })
  );
  box.appendChild(title);

  const globals = stack.loader_globals || (stack.loader_globals = {});
  const globalsLine = document.createElement("div");
  globalsLine.className = "dsm-grid2";
  globalsLine.append(
    labelledControl("Stack enabled", makeCheckbox(globals.stack_enabled ?? true, (checked) => {
      updateCharacterLoaderGlobals(character, stack, { stack_enabled: checked });
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: stack.slot });
    })),
    labelledControl("Auto-strength", makeCheckbox(globals.auto_strength_enabled ?? false, (checked) => {
      updateCharacterLoaderGlobals(character, stack, { auto_strength_enabled: checked });
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: stack.slot });
    })),
    labelledControl("Analysis device", makeSelect(AUTO_STRENGTH_DEVICE_CHOICES, normalizeDevice(globals.auto_strength_device ?? "gpu"), (value) => {
      updateCharacterLoaderGlobals(character, stack, { auto_strength_device: value });
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: stack.slot });
    })),
    labelledControl("Ratio floor", makeInput(globals.auto_strength_ratio_floor ?? 0.3, (value) => {
      updateCharacterLoaderGlobals(character, stack, { auto_strength_ratio_floor: normalizeNumber(value, 0.3) });
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: stack.slot });
    }, { type: "number", step: "0.01" })),
    labelledControl("Ratio ceiling", makeInput(globals.auto_strength_ratio_ceiling ?? 1.5, (value) => {
      updateCharacterLoaderGlobals(character, stack, { auto_strength_ratio_ceiling: normalizeNumber(value, 1.5) });
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: stack.slot });
    }, { type: "number", step: "0.01" }))
  );
  box.appendChild(globalsLine);

  if (!stack.loras.length) {
    const empty = document.createElement("div");
    empty.className = "dsm-muted";
    empty.textContent = `No LoRA rows saved for slot ${stack.slot}.`;
    box.appendChild(empty);
  }

  stack.loras.forEach((row, index) => {
    const line = document.createElement("div");
    line.className = "dsm-lora-row";
    const enabled = makeCheckbox(row.enabled, (checked) => {
      row.enabled = checked;
      syncLegacyLoaderMirror(character);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: stack.slot });
    });
    const name = makeInput(row.name, (value) => {
      row.name = value.trim() || "None";
      syncLegacyLoaderMirror(character);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: stack.slot });
    });
    const sm = makeInput(row.strength_model, (value) => {
      row.strength_model = normalizeNumber(value, row.strength_model);
      syncLegacyLoaderMirror(character);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: stack.slot });
    }, { type: "number", step: "0.05" });
    const sc = makeInput(row.strength_clip, (value) => {
      row.strength_clip = normalizeNumber(value, row.strength_clip);
      syncLegacyLoaderMirror(character);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: stack.slot });
    }, { type: "number", step: "0.05" });
    line.append(enabled, name, sm, sc, makeButton("×", () => {
      stack.loras.splice(index, 1);
      syncLegacyLoaderMirror(character);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: stack.slot, status: `Removed LoRA row from ${stack.slot}.` });
    }));
    box.appendChild(line);
  });

  section.appendChild(box);
}

function renderLoraPanelContent(section, node, state, uiState, character, prompt) {
  const header = document.createElement("div");
  header.className = "dsm-toolbar";
  header.append(
    makeButton("Save connected loaders", () => {
      const controlledLoaders = getControlledNodes(node).filter(isDoraLoaderNode);
      const loaders = controlledLoaders.length ? controlledLoaders : uniqueNodes(getOutputTargets(node, OUTPUT_NAMES.lora)).filter(isDoraLoaderNode);
      let count = 0;
      loaders.forEach((loader, index) => {
        const stack = extractLoraStackFromNode(loader, index);
        if (!stack) return;
        setCharacterLoaderStack(character, stack);
        count += 1;
      });
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: count ? `Saved ${count} connected DoRA loader${count === 1 ? "" : "s"}.` : "No connected DoRA loader found." });
    }),
    makeButton("Apply connected loaders", () => {
      const controlledLoaders = getControlledNodes(node).filter(isDoraLoaderNode);
      const loaders = controlledLoaders.length ? controlledLoaders : uniqueNodes(getOutputTargets(node, OUTPUT_NAMES.lora)).filter(isDoraLoaderNode);
      let count = 0;
      for (const loader of loaders) if (applyLoraStackToNode(loader, character)) count += 1;
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: count ? `Applied saved LoRA stacks to ${count} connected loader${count === 1 ? "" : "s"}.` : "No connected DoRA loader accepted a matching stack." });
    }),
    makeButton("Add loader stack", () => {
      const stack = defaultLoaderStack(`loader_${getCharacterLoaderStacks(character).length + 1}`, `Loader ${getCharacterLoaderStacks(character).length + 1}`);
      character.loader_stacks.push(stack);
      syncLegacyLoaderMirror(character);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: `Added loader stack ${stack.slot}.` });
    })
  );
  section.appendChild(header);

  const note = document.createElement("div");
  note.className = "dsm-muted";
  note.textContent = "Each DoRA loader is matched by its State slot widget. Use unique slots, e.g. face, outfit, style, refiner.";
  section.appendChild(note);

  for (const [index, stack] of getCharacterLoaderStacks(character).entries()) {
    renderLoraStackEditor(section, node, state, uiState, character, prompt, stack, index);
  }
}


function renderSettingsPanelContent(section, node, state, uiState, character, prompt) {
  const primaryStack = pickPrimarySettingsLoaderStack(node, character);
  const globals = primaryStack.loader_globals || (primaryStack.loader_globals = {});
  const loaderSettingsNote = document.createElement("div");
  loaderSettingsNote.className = "dsm-muted";
  loaderSettingsNote.textContent = `Loader settings shown for State slot: ${primaryStack.slot}`;
  const grid = document.createElement("div");
  grid.className = "dsm-grid2";

  const stackEnabled = makeCheckbox(globals.stack_enabled ?? true, (checked) => {
    updateCharacterLoaderGlobals(character, primaryStack, { stack_enabled: checked });
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: primaryStack.slot });
  });
  const autoStrength = makeCheckbox(globals.auto_strength_enabled ?? false, (checked) => {
    updateCharacterLoaderGlobals(character, primaryStack, { auto_strength_enabled: checked });
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: primaryStack.slot });
  });
  const device = makeSelect(AUTO_STRENGTH_DEVICE_CHOICES, normalizeDevice(globals.auto_strength_device ?? "gpu"), (value) => {
    updateCharacterLoaderGlobals(character, primaryStack, { auto_strength_device: value });
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: primaryStack.slot });
  });
  const broadcastMods = makeCheckbox(globals.broadcast_modulations ?? true, (checked) => {
    updateCharacterLoaderGlobals(character, primaryStack, { broadcast_modulations: checked });
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: primaryStack.slot });
  });
  const floor = makeInput(globals.auto_strength_ratio_floor ?? 0.3, (value) => {
    updateCharacterLoaderGlobals(character, primaryStack, { auto_strength_ratio_floor: normalizeNumber(value, 0.3) });
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: primaryStack.slot });
  }, { type: "number", step: "0.01" });
  const ceiling = makeInput(globals.auto_strength_ratio_ceiling ?? 1.5, (value) => {
    updateCharacterLoaderGlobals(character, primaryStack, { auto_strength_ratio_ceiling: normalizeNumber(value, 1.5) });
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: primaryStack.slot });
  }, { type: "number", step: "0.01" });
  const sliceFix = makeCheckbox(globals.dora_slice_fix ?? true, (checked) => {
    updateCharacterLoaderGlobals(character, primaryStack, { dora_slice_fix: checked });
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: primaryStack.slot });
  });
  const adalnFix = makeCheckbox(globals.dora_adaln_swap_fix ?? true, (checked) => {
    updateCharacterLoaderGlobals(character, primaryStack, { dora_adaln_swap_fix: checked });
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, syncLoaderSlot: primaryStack.slot });
  });

  section.appendChild(loaderSettingsNote);
  grid.append(
    labelledControl("Stack enabled", stackEnabled),
    labelledControl("Auto-strength", autoStrength),
    labelledControl("Analysis device", device),
    labelledControl("Broadcast modulation", broadcastMods),
    labelledControl("Ratio floor", floor),
    labelledControl("Ratio ceiling", ceiling),
    labelledControl("Slice fix", sliceFix),
    labelledControl("AdaLN swap fix", adalnFix)
  );

  const settingsJson = makeTextarea(JSON.stringify(prompt.settings || {}, null, 2), (value) => {
    const parsed = safeJsonParse(value, null);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      prompt.settings = normalizeSettings(parsed);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, render: false });
    }
  }, { placeholder: "Saved node settings JSON. Save connected/selected nodes to populate this." });
  settingsJson.addEventListener("change", () => {
    settingsJson.value = JSON.stringify(normalizeSettings(prompt.settings), null, 2);
    syncLegacyLoaderMirror(character);
    updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id });
  });

  const snapshots = normalizeNodeSnapshots(prompt.settings?.nodes);
  const summary = document.createElement("div");
  summary.className = "dsm-lora-summary";
  const lines = [];
  if (snapshots.length) {
    lines.push(`Captured settings nodes: ${snapshots.length}`);
    lines.push(...snapshots.slice(0, 12).map((snap) => `- ${snap.identity?.title || snap.identity?.comfyClass || snap.identity?.type || snap.key || "node"}`));
  }
  summary.textContent = lines.length ? lines.join("\n") : "No saved settings snapshots. Use Save connected or Save selected.";

  const settingsToolbar = document.createElement("div");
  settingsToolbar.className = "dsm-toolbar";
  settingsToolbar.append(
    makeButton("Clear settings", () => {
      prompt.settings = {};
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: "Cleared prompt settings." });
    }),
    makeButton("Save selected settings", () => {
      const selected = getSelectedGraphNodes().filter((target) => target && target !== node && !isDoraLoaderNode(target) && !isPromptLikeNode(target));
      const snapshots = mergeCapturedSettings(prompt, selected, { replaceNodes: true });
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: snapshots.length ? `Saved ${snapshots.length} selected settings node${snapshots.length === 1 ? "" : "s"}.` : "No selected settings nodes found." });
    }),
    makeButton("Apply selected settings", () => {
      const selected = getSelectedGraphNodes().filter((target) => target && target !== node && !isDoraLoaderNode(target));
      const count = applySettingsToNodes(selected, prompt.settings);
      updateState(node, state, uiState, { characterId: character.id, promptId: prompt.id, status: count ? `Applied settings to ${count} selected node${count === 1 ? "" : "s"}.` : "No selected node matched the saved settings." });
    })
  );

  section.append(grid, settingsToolbar, labelledControl("Settings summary", summary), labelledControl("Settings JSON", settingsJson));
}

function libraryRenderKey(node, state, uiState, mode) {
  const stateKey = canonicalJson(state);
  return [
    mode,
    stateKey,
    uiState.queue_character_wildcard ? "1" : "0",
    queueCharacterIdsExplicit(state, uiState).join(","),
  ].join("\u0000");
}

function updateLibrarySelection(library, characterId, promptId) {
  if (!library) return;
  for (const item of library.querySelectorAll("[data-library-item]")) {
    const selected = item.dataset.libraryItem === "preset"
      ? item.dataset.characterId === characterId && item.dataset.promptId === promptId
      : item.dataset.characterId === characterId;
    item.classList.toggle("selected", selected);
    if (selected) item.setAttribute("aria-current", "true");
    else item.removeAttribute("aria-current");
  }
}

function renderNode(node) {
  const ctx = node.__dsm;
  if (!ctx?.root) return;
  const { state, uiState } = getRenderableState(node);
  const { character, prompt } = ensureSelection(node, state);
  const mode = ctx.libraryMode === "characters" ? "characters" : "presets";
  const key = libraryRenderKey(node, state, uiState, mode);
  let library = ctx.libraryElement;
  let preservedScroll = null;
  if (!library || ctx.libraryKey !== key) {
    library = renderLibrary(node, state, uiState, character, prompt);
    ctx.libraryElement = library;
    ctx.libraryKey = key;
  } else {
    const grid = library.querySelector(`[data-scroll-key="${mode}"]`);
    if (grid) {
      preservedScroll = { element: grid, top: grid.scrollTop };
      ctx.scrollPositions[mode] = preservedScroll.top;
    }
    library.remove();
    updateLibrarySelection(library, character.id, prompt.id);
  }
  ctx.root.replaceChildren();
  ctx.root.className = "dsm-root";
  ctx.root.append(renderHeader(node, state, uiState, character, prompt));
  const main = document.createElement("div");
  main.className = "dsm-main";
  main.append(library, renderPromptPanel(node, state, uiState, character, prompt));
  ctx.root.appendChild(main);
  if (preservedScroll) {
    const restoreScroll = () => {
      if (!preservedScroll.element.isConnected) return;
      preservedScroll.element.scrollTop = preservedScroll.top;
      ctx.scrollPositions[mode] = preservedScroll.element.scrollTop;
    };
    restoreScroll();
    requestAnimationFrame(restoreScroll);
  }
}

function ensureStyles() {
  if (document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = `
    .dsm-root {
      box-sizing: border-box;
      width: 100%;
      height: 100%;
      min-height: 0;
      padding: 8px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      gap: 8px;
      color: var(--input-text, #ddd);
      background: rgba(20, 20, 20, .18);
      font: 12px/1.35 system-ui, sans-serif;
    }
    .dsm-root *, .dsm-root *::before, .dsm-root *::after { box-sizing: border-box; }
    .dsm-section {
      border: 1px solid rgba(128,128,128,.35);
      border-radius: 8px;
      padding: 8px;
      background: rgba(0,0,0,.10);
    }
    .dsm-global-header { flex: 0 0 auto; min-width: 0; padding: 7px 8px; }
    .dsm-global-toolbar { margin: 0; }
    .dsm-heading { flex: 1 1 180px; min-width: 130px; overflow: hidden; }
    .dsm-title, .dsm-section-title { font-weight: 700; opacity: .96; }
    .dsm-title { font-size: 13px; }
    .dsm-selection-path { margin-top: 1px; opacity: .66; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .dsm-main {
      flex: 1 1 auto;
      min-height: 0;
      display: grid;
      grid-template-columns: minmax(390px, 1.35fr) minmax(340px, .9fr);
      gap: 8px;
      overflow: hidden;
    }
    .dsm-library {
      min-height: 0;
      min-width: 0;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      gap: 7px;
      border-color: rgba(150,175,220,.46);
      background: rgba(20,30,48,.16);
    }
    .dsm-library-header { display: flex; align-items: center; justify-content: space-between; gap: 10px; min-width: 0; }
    .dsm-library-title-group { display: flex; align-items: baseline; gap: 7px; min-width: 0; }
    .dsm-library-count { opacity: .62; white-space: nowrap; }
    .dsm-library-tabs { flex: 0 0 auto; }
    .dsm-library-search { width: 100%; flex: 0 0 auto; }
    .dsm-library-grid {
      flex: 1 1 auto;
      min-height: 0;
      overflow: auto;
      overscroll-behavior: contain;
      display: grid;
      align-content: start;
      gap: 6px;
      padding: 1px 3px 2px 1px;
      scrollbar-gutter: stable;
    }
    .dsm-preset-grid { grid-template-columns: repeat(auto-fill, minmax(184px, 1fr)); }
    .dsm-character-grid { grid-template-columns: repeat(auto-fill, minmax(148px, 1fr)); }
    .dsm-library-actions { flex: 0 0 auto; margin: 0; padding-top: 1px; }
    .dsm-library-empty { grid-column: 1 / -1; padding: 24px 10px; text-align: center; opacity: .6; }
    .dsm-library [hidden] { display: none !important; }
    .dsm-preset-tile, .dsm-character-tile {
      color: var(--input-text, #ddd);
      background: var(--comfy-input-bg, #222);
      border: 1px solid rgba(128,128,128,.42);
      border-radius: 7px;
      cursor: pointer;
      min-width: 0;
      content-visibility: auto;
      contain-intrinsic-size: 80px;
    }
    .dsm-preset-tile {
      display: grid;
      grid-template-columns: 58px minmax(0, 1fr);
      gap: 7px;
      min-height: 72px;
      padding: 6px;
      align-items: stretch;
    }
    .dsm-preset-body { min-width: 0; display: flex; flex-direction: column; justify-content: center; gap: 2px; }
    .dsm-preset-name, .dsm-character-name {
      font-size: 13px;
      font-weight: 700;
      line-height: 1.25;
      overflow-wrap: anywhere;
      word-break: break-word;
      white-space: normal;
    }
    .dsm-preset-meta { font-size: 11px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .dsm-preset-thumb, .dsm-thumb, .dsm-large-thumb {
      display: flex;
      align-items: center;
      justify-content: center;
      border: 1px solid rgba(128,128,128,.32);
      border-radius: 6px;
      overflow: hidden;
      background: rgba(0,0,0,.22);
      color: rgba(220,220,220,.72);
    }
    .dsm-preset-thumb { width: 58px; min-height: 58px; font-size: 16px; font-weight: 700; }
    .dsm-preset-thumb img, .dsm-thumb img, .dsm-large-thumb img { width: 100%; height: 100%; object-fit: cover; display: block; }
    .dsm-character-tile {
      display: flex;
      flex-direction: column;
      align-items: stretch;
      gap: 4px;
      text-align: left;
      min-height: 132px;
      padding: 6px;
      contain-intrinsic-size: 132px;
    }
    .dsm-thumb { height: 62px; font-size: 20px; font-weight: 700; }
    .dsm-character-tile:focus, .dsm-preset-tile:focus { outline: 1px solid rgba(180,210,255,.75); outline-offset: 1px; }
    .dsm-root button.selected, .dsm-character-tile.selected, .dsm-preset-tile.selected {
      border-color: rgba(180,210,255,.86);
      background: rgba(100,140,220,.22);
    }
    .dsm-character-tile.queued:not(.selected) { border-color: rgba(180,210,255,.55); background: rgba(100,140,220,.12); }
    .dsm-character-tile.prepared:not(.selected) { border-color: rgba(128,128,128,.62); background: rgba(255,255,255,.035); }
    .dsm-character-queue { display: flex; align-items: center; gap: 5px; margin-top: auto; opacity: .86; cursor: pointer; }
    .dsm-character-queue input { margin: 0; }
    .dsm-editor {
      min-height: 0;
      min-width: 0;
      overflow: auto;
      display: flex;
      flex-direction: column;
      gap: 8px;
      scrollbar-gutter: stable;
    }
    .dsm-editor > .dsm-tabs { position: sticky; top: -8px; z-index: 2; padding: 1px 0 7px; background: var(--comfy-menu-bg, #1b1b1b); background: color-mix(in srgb, var(--comfy-menu-bg, #1b1b1b) 92%, transparent); }
    .dsm-editor-content { display: flex; flex-direction: column; gap: 8px; min-width: 0; }
    .dsm-toolbar { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-bottom: 6px; }
    .dsm-tabs { display: flex; gap: 5px; flex-wrap: wrap; }
    .dsm-muted { opacity: .68; white-space: pre-wrap; }
    .dsm-status { border-top: 1px solid rgba(128,128,128,.25); padding-top: 6px; opacity: .78; }
    .dsm-warning { margin-top: 6px; border: 1px solid rgba(255,190,90,.7); border-radius: 6px; padding: 6px; background: rgba(255,170,0,.12); color: var(--input-text, #f2e6cc); display: flex; gap: 8px; align-items: flex-start; justify-content: space-between; }
    .dsm-warning span { min-width: 0; }
    .dsm-flex { flex: 1 1 auto; min-width: 0; }
    .dsm-root input, .dsm-root select, .dsm-root textarea, .dsm-root button {
      font: inherit;
      color: var(--input-text, #ddd);
      background: var(--comfy-input-bg, #222);
      border: 1px solid rgba(128,128,128,.45);
      border-radius: 5px;
      padding: 4px 6px;
      min-width: 0;
    }
    .dsm-root button { cursor: pointer; white-space: nowrap; }
    .dsm-root button.dsm-primary { border-color: rgba(145,180,240,.66); background: rgba(70,110,185,.24); }
    .dsm-root textarea { width: 100%; min-height: 86px; resize: vertical; }
    .dsm-root input[type="checkbox"] { width: auto; }
    .dsm-labelled { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
    .dsm-labelled > span { opacity: .68; }
    .dsm-large-thumb { min-height: 170px; max-height: 320px; cursor: pointer; }
    .dsm-large-thumb.dragging { border-color: rgba(180,210,255,.9); }
    .dsm-grid2 { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 8px; }
    .dsm-stack-box { border: 1px solid rgba(128,128,128,.28); border-radius: 7px; padding: 7px; display: flex; flex-direction: column; gap: 7px; background: rgba(0,0,0,.10); }
    .dsm-lora-row { display: grid; grid-template-columns: auto minmax(110px, 1fr) 76px 76px auto; gap: 6px; align-items: center; }
    .dsm-prompt-box { display: grid; grid-template-columns: 94px minmax(90px, .8fr) minmax(110px, 1fr) auto; gap: 6px; align-items: end; }
    .dsm-prompt-box .dsm-labelled:last-child { grid-column: 1 / -1; }
    .dsm-lora-summary { white-space: pre-wrap; border: 1px solid rgba(128,128,128,.35); border-radius: 6px; padding: 6px; min-height: 58px; max-height: 190px; overflow: auto; background: rgba(0,0,0,.16); }
    .dsm-queue-options { display: grid; grid-template-columns: minmax(0, 1fr); gap: 6px; }
    .dsm-checkline { display: grid; grid-template-columns: auto minmax(0, 1fr); gap: 7px; align-items: start; border: 1px solid rgba(128,128,128,.24); border-radius: 6px; padding: 6px; background: rgba(255,255,255,.025); }
    .dsm-checkline input { margin-top: 2px; }
    .dsm-checkline-text { display: flex; flex-direction: column; gap: 2px; min-width: 0; }
    .dsm-checkline-text strong { font-weight: 650; }
    .dsm-checkline-text small { opacity: .68; line-height: 1.3; }
    .dsm-queue-character-picker { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 5px; max-height: 260px; overflow: auto; padding: 2px; }
    .dsm-queue-character-row { display: grid; grid-template-columns: auto minmax(0, 1fr) auto; align-items: center; gap: 6px; padding: 5px 6px; border: 1px solid rgba(128,128,128,.24); border-radius: 6px; }
    .dsm-queue-character-row span { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .dsm-queue-character-row small { opacity: .62; }
    .dsm-queue-summary { opacity: .78; white-space: pre-wrap; border-top: 1px solid rgba(128,128,128,.22); padding-top: 6px; }
    @media (max-width: 760px) {
      .dsm-root { overflow: auto; }
      .dsm-main { grid-template-columns: 1fr; grid-template-rows: minmax(360px, 1fr) minmax(320px, auto); overflow: visible; }
      .dsm-editor { overflow: visible; }
      .dsm-library { min-height: 360px; }
      .dsm-grid2 { grid-template-columns: 1fr; }
    }
  `;
  document.head.appendChild(style);
}

function initializeNode(node, widget) {
  if (node.__dsmInitialized) return widget;
  node.__dsmInitialized = true;
  node.__dsmWidget = widget;
  node.resizable = true;

  const widgets = getWidgets(node);
  for (const hidden of [widgets.stateWidget, widgets.uiStateWidget, widgets.characterWidget, widgets.promptWidget]) hideWidget(hidden);

  const oldSize = node.size || [MIN_NODE_WIDTH, MIN_NODE_HEIGHT];
  node.min_size = [MIN_NODE_WIDTH, MIN_NODE_HEIGHT];
  node.setSize?.([Math.max(oldSize[0], MIN_NODE_WIDTH), Math.max(oldSize[1], MIN_NODE_HEIGHT)]);

  stateLibraryClient.nodes.add(node);
  let newNodeLoadFrame = 0;

  const load = async (resolution = null) => {
    const token = (node.__dsmLibraryLoadToken || 0) + 1;
    node.__dsmLibraryLoadToken = token;
    const currentWidgets = getWidgets(node);
    const embeddedLegacy = parseLegacyEmbeddedState(widgetValue(currentWidgets.stateWidget, ""));
    if (embeddedLegacy && !isDefaultStateValue(embeddedLegacy)) {
      node.__dsmPendingLegacyState = structuredCloneCompat(embeddedLegacy);
    }
    const legacy = node.__dsmPendingLegacyState || embeddedLegacy;
    // Keep queued prompt generation free of the embedded payload. Until the
    // migration succeeds, onSerialize writes the stashed legacy state back to
    // workflow JSON so a transient server failure cannot destroy it.
    setWidgetValue(currentWidgets.stateWidget, serializeBinding());
    node.properties = node.properties || {};
    delete node.properties.dora_state_manager;
    delete node.properties.dora_state_manager_backup_node_uid;

    const selected = resolution || selectionResolutionForLibraryLoad(node);
    const characterId = selected.characterId;
    const promptId = selected.promptId;
    try {
      const loaded = await initializeStateLibrary(
        node,
        legacy,
        characterId,
        promptId,
        token,
        { selectionAuthoritative: selected.authoritative === true },
      );
      if (loaded) {
        delete node.__dsmPendingLegacyState;
        node.__dsmLibraryHydrated = true;
        schedulePostLoadLoaderSync(node);
      }
    } catch (err) {
      if (node.__dsmLibraryLoadToken !== token) return;
      const fallback = stateViewForSelection(characterId, promptId);
      const uiState = normalizeUiState(widgetValue(currentWidgets.uiStateWidget, serializeUiState(defaultUiState())));
      cacheRenderableState(node, fallback, {
        ...uiState,
        status: `State Manager library load failed: ${err?.message || err}`,
      });
      scheduleRender(node);
    }
  };

  node.__dsmScheduleNewNodeLibraryLoad = () => {
    if (newNodeLoadFrame || node.__dsmLoadedGraphSeen || node.__dsmWorkflowConfigured) return;
    newNodeLoadFrame = requestAnimationFrame(() => {
      newNodeLoadFrame = 0;
      if (node.__dsmLoadedGraphSeen || node.__dsmWorkflowConfigured) return;
      void load(selectionResolutionForLibraryLoad(node));
    });
  };

  node.__dsmLoadConfiguredLibrary = () => {
    if (newNodeLoadFrame) {
      cancelAnimationFrame(newNodeLoadFrame);
      newNodeLoadFrame = 0;
    }
    const resolution = node.__dsmStartupSelection || selectionResolutionForLibraryLoad(node);
    void load(resolution);
  };

  chainNodeCallback(node, "onConfigure", function (serializedNode) {
    node.__dsmWorkflowConfigured = true;
    if (newNodeLoadFrame) {
      cancelAnimationFrame(newNodeLoadFrame);
      newNodeLoadFrame = 0;
    }

    // ComfyUI has restored the hidden widget values before onConfigure. Capture
    // their provenance synchronously and put the selected UUIDs back on the live
    // widgets before any async library request or post-load serialization can
    // observe constructor defaults.
    const resolution = selectionResolutionForLibraryLoad(node, serializedNode);
    node.__dsmStartupSelection = resolution;
    applySelectionIdentity(node, resolution);
    if (resolution.authoritative) {
      rememberAuthoritativeSelection(node, resolution.characterId, resolution.promptId);
      if (resolution.source === "legacy_mirror") {
        // One-time migration from the early PR #82 workflow mirror to the
        // browser-local distribution-safe binding.
        writeSelectionMirror(node, resolution.characterId, resolution.promptId);
      }
    }
  });

  chainNodeCallback(node, "onResize", function () {
    syncDomWidgetSize(node, widget);
    scheduleRender(node);
  });

  chainNodeCallback(node, "onRemoved", function () {
    stateLibraryClient.nodes.delete(node);
    const ctx = node.__dsm;
    if (!ctx) return;
    if (ctx.renderFrame) {
      cancelAnimationFrame(ctx.renderFrame);
      ctx.renderFrame = 0;
    }
    if (ctx.postLoadSyncFrame) {
      cancelAnimationFrame(ctx.postLoadSyncFrame);
      ctx.postLoadSyncFrame = 0;
    }
    if (newNodeLoadFrame) {
      cancelAnimationFrame(newNodeLoadFrame);
      newNodeLoadFrame = 0;
    }
  });

  scheduleRender(node);
  return widget;
}


function queueSessionTotalFromArguments(number, batchCount) {
  const batch = Number(batchCount);
  if (Number.isFinite(batch) && batch > 0) return Math.max(1, Math.floor(batch));
  const count = Number(number);
  if (Number.isFinite(count) && count > 1) return Math.max(1, Math.floor(count));
  return 1;
}

function startDsmQueueSession(number, batchCount) {
  dsmQueueSession.active = true;
  dsmQueueSession.total = queueSessionTotalFromArguments(number, batchCount);
  dsmQueueSession.nextIndex = 0;
  dsmQueueSession.startedAt = Date.now();
  dsmQueueSession.promptPools = new Map();
}

function finishDsmQueueSession(startedAt) {
  setTimeout(() => {
    if (dsmQueueSession.startedAt === startedAt) dsmQueueSession.active = false;
  }, 0);
}

function nextDsmQueueIndex(index) {
  const now = Date.now();
  if (!dsmQueueSession.active || now - dsmQueueSession.startedAt > QUEUE_SESSION_MAX_AGE_MS) {
    dsmQueueSession.active = true;
    dsmQueueSession.total = 1;
    dsmQueueSession.nextIndex = 0;
    dsmQueueSession.startedAt = now;
    dsmQueueSession.promptPools = new Map();
  }
  const queueIndex = dsmQueueSession.nextIndex;
  dsmQueueSession.nextIndex += 1;
  return queueIndex;
}

// ComfyUI's flattened execution IDs are colon-separated graph instance
// paths. A suffix match alone can select an unrelated node with the same ID.
function queuedNodeAt(graph, executionId) {
  const parts=String(executionId).split(":");
  let current=graph,node=null;
  for (let i=0;i<parts.length;i++) {
    node=current?._nodes?.find(n=>String(n.id)===parts[i]);
    if (!node) {
      const candidate=current?.getNodeById?.(parts[i]);
      node=String(candidate?.id)===parts[i]?candidate:null;
    }
    if (!node) return null;
    if (i<parts.length-1) current=node.subgraph;
  }
  return node;
}
function queuedNodeEntries(promptPayload,graph=app.graph) {
  return Object.entries(promptPayload?.output||{}).map(([id,output])=>({id,output,node:queuedNodeAt(graph,id)}))
    .filter(entry=>entry.node);
}
function queueOutputKeysForNode(promptPayload, node) {
  const keys=queuedNodeEntries(promptPayload).filter(entry=>entry.node===node).map(entry=>entry.id);
  // Older direct API fixtures can provide a root node independently of the live graph.
  const id=String(node?.id??"");
  if(!keys.length && id && !node?.graph && promptPayload?.output?.[id])keys.push(id);
  return keys;
}

function findWorkflowNodeForPromptNode(promptPayload, node, promptId = null) {
  const workflowNodes = promptPayload?.workflow?.nodes;
  if (!Array.isArray(workflowNodes)) return null;
  const idText = String(promptId ?? node?.id ?? "");
  return workflowNodes.find((item) => String(item?.id) === idText)
    || workflowNodes.find((item) => String(item?.id) === String(node?.id ?? ""))
    || null;
}

function syncQueuedWorkflowWidget(promptPayload, node, widget, value, promptId = null) {
  if (!widget) return false;
  const workflowNode = findWorkflowNodeForPromptNode(promptPayload, node, promptId);
  const index = (node?.widgets || []).indexOf(widget);
  if (!workflowNode || !Array.isArray(workflowNode.widgets_values) || index < 0) return false;
  workflowNode.widgets_values[index] = value;
  return true;
}

function setQueuedInput(promptPayload, node, inputName, value, { addIfMissing = false, syncWidget = true } = {}) {
  if (!promptPayload?.output || !node || !inputName) return 0;
  let changed = 0;
  const widget = syncWidget ? widgetByExactName(node, inputName) : null;
  for (const promptId of queueOutputKeysForNode(promptPayload, node)) {
    const outputNode = promptPayload.output?.[promptId];
    const inputs = outputNode?.inputs;
    if (!inputs) continue;
    if (!addIfMissing && !Object.prototype.hasOwnProperty.call(inputs, inputName)) continue;
    inputs[inputName] = structuredCloneCompat(value);
    syncQueuedWorkflowWidget(promptPayload, node, widget, value, promptId);
    changed += 1;
  }
  return changed;
}

function setQueuedWidgetInput(promptPayload, node, widgetName, value) {
  return setQueuedInput(promptPayload, node, widgetName, value, { addIfMissing: false, syncWidget: false });
}

function readQueuedInput(promptPayload, node, inputName) {
  if (!promptPayload?.output || !node || !inputName) return undefined;
  for (const promptId of queueOutputKeysForNode(promptPayload, node)) {
    const inputs = promptPayload.output?.[promptId]?.inputs;
    if (inputs && Object.prototype.hasOwnProperty.call(inputs, inputName)) return inputs[inputName];
  }
  return undefined;
}

function readQueuedStateSeed(promptPayload, node) {
  const raw = readQueuedInput(promptPayload, node, "seed");
  if (raw === undefined) return null;
  const seed = normalizeSeedInteger(raw, STATE_SEED_RANDOM);
  return STATE_SEED_SPECIALS.includes(seed) ? null : seed;
}

function firstControlledStateSeed(managerNode, promptPayload) {
  const controlled = getControlledNodes(managerNode).filter((node) => node && node !== managerNode && isStateSeedNode(node));
  for (const node of controlled) {
    const seed = readQueuedStateSeed(promptPayload, node);
    if (seed != null) return { node, seed };
  }
  return null;
}

function serializeQueuedUiStateIdentity(uiState, characterId, promptId) {
  return JSON.stringify({
    ...safeJsonParse(serializeWorkflowUiState(uiState), {}),
    // The persistent library is request-user scoped. Prompt handlers do not have
    // the original HTTP request, so carry the resolved browser/API user only in
    // the queued payload. serializeWorkflowUiState() intentionally omits it.
    __dsm_library_user_id: stateLibraryClient.userId,
    __dsm_queued_runtime_character_id: String(characterId ?? ""),
    __dsm_queued_runtime_prompt_id: String(promptId ?? ""),
    __dsm_frontend_prompt_contract_version: 5,
    __dsm_frontend_prompt_contract_revision: "backend-document-write-v1",
  }, null, 0);
}

function serializeQueuedUiStateOverride(uiState, characterId, promptId, runtimeSeed, _queueIndex, _total) {
  // ComfyUI hashes literal inputs of every ancestor when deciding whether to
  // reuse a sampler's cached result. Queue position and a per-request nonce do
  // not describe generation state: changing only Video Combine would otherwise
  // invalidate State Manager and every downstream sampler on every submission.
  //
  // Only selected preset and tenant identity belong in this manager's key.
  // Seed values belong to the independent seed node. The backend snapshots the
  // selected preset and library revision for cache-safe execution.
  return JSON.stringify({
    ...safeJsonParse(serializeQueuedUiStateIdentity(uiState, characterId, promptId), {}),
  }, null, 0);
}

function setQueuedStateManagerRuntimeState(promptPayload, node, uiState, characterId, promptId, runtimeSeed, queueIndex, total) {
  return setQueuedInput(
    promptPayload,
    node,
    UI_STATE_WIDGET,
    serializeQueuedUiStateOverride(uiState, characterId, promptId, runtimeSeed, queueIndex, total),
    { addIfMissing: true, syncWidget: false }
  );
}

function setQueuedStateManagerSelection(promptPayload, node, characterId, promptId) {
  let changed = 0;
  changed += setQueuedInput(promptPayload, node, SELECTED_CHARACTER_WIDGET, characterId, { addIfMissing: false, syncWidget: false });
  changed += setQueuedInput(promptPayload, node, SELECTED_PROMPT_WIDGET, promptId, { addIfMissing: false, syncWidget: false });
  return changed;
}

function shuffledPromptPool(prompts, avoidPromptId = "") {
  const pool = [...prompts];
  for (let i = pool.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  if (pool.length > 1 && avoidPromptId && pool[0]?.id === avoidPromptId) {
    const swapIndex = pool.findIndex((prompt, index) => index > 0 && prompt?.id !== avoidPromptId);
    if (swapIndex > 0) [pool[0], pool[swapIndex]] = [pool[swapIndex], pool[0]];
  }
  return pool;
}

function nextQueuedPromptFromPool(managerNode, character, prompts) {
  if (!Array.isArray(prompts) || !prompts.length) return null;
  if (prompts.length === 1) return prompts[0];
  if (!(dsmQueueSession.promptPools instanceof Map)) dsmQueueSession.promptPools = new Map();
  const key = `${managerNode?.id ?? "manager"}:${character?.id ?? "character"}`;
  let entry = dsmQueueSession.promptPools.get(key);
  const promptIds = prompts.map((prompt) => String(prompt?.id ?? "")).join("\n");
  if (!entry || entry.promptIds !== promptIds || !Array.isArray(entry.pool) || !entry.pool.length) {
    entry = { promptIds, lastId: entry?.lastId || "", pool: shuffledPromptPool(prompts, entry?.lastId || "") };
  }
  const prompt = entry.pool.shift() || prompts[0];
  entry.lastId = String(prompt?.id ?? "");
  if (!entry.pool.length) entry.pool = shuffledPromptPool(prompts, entry.lastId);
  dsmQueueSession.promptPools.set(key, entry);
  return prompt;
}

function selectQueuedCharacterAndPrompt(managerNode, state, uiState, currentCharacterId, currentPromptId, queueIndex, total) {
  const current = selectedCharacter(state, currentCharacterId) || state.characters[0];
  let character = current;
  if (uiState.queue_character_wildcard) {
    const ids = validQueueCharacterIds(state, uiState, current?.id || currentCharacterId);
    if (ids.length) {
      const safeTotal = Math.max(1, Number(total) || 1);
      const chunkIndex = Math.min(ids.length - 1, Math.floor((Math.max(0, queueIndex) * ids.length) / safeTotal));
      character = selectedCharacter(state, ids[chunkIndex]) || current;
    }
  }

  let prompt = selectedPrompt(character, character?.id === current?.id ? currentPromptId : "") || character?.prompts?.[0];
  const prompts = Array.isArray(character?.prompts) ? character.prompts : [];
  if (uiState.queue_prompt_wildcard && prompts.length) {
    prompt = nextQueuedPromptFromPool(managerNode, character, prompts) || prompt;
  }
  return { character, prompt };
}

function buildQueuedDoraStatePayload(character, prompt) {
  syncLegacyLoaderMirror(character);
  syncPromptTextMirror(prompt);
  const loaderStacks = getCharacterLoaderStacks(character).map((stack) => structuredCloneCompat(stack));
  const defaultStack = findCharacterLoaderStack(character, "default") || loaderStacks[0] || defaultLoaderStack();
  const textBoxes = normalizePromptTextBoxes(prompt);
  const positiveBox = findPromptTextBox(prompt, "positive", "default") || textBoxes.find((box) => box.role === "positive");
  const negativeBox = findPromptTextBox(prompt, "negative", "default") || textBoxes.find((box) => box.role === "negative");
  const referenceImage = normalizeThumbnail(prompt?.reference_image);
  const fileimagePrefix = String(prompt?.fileimage_prefix ?? "").trim();
  return {
    version: 2,
    kind: "dora_state_manager_state",
    character: {
      id: String(character?.id ?? ""),
      name: String(prompt?.name ?? character?.name ?? ""),
      thumbnail: normalizeThumbnail(character?.thumbnail),
    },
    prompt: {
      id: String(prompt?.id ?? ""),
      name: String(prompt?.name ?? ""),
      reference_image: referenceImage,
      fileimage_prefix: fileimagePrefix,
    },
    loader_stacks: loaderStacks,
    loras: structuredCloneCompat(defaultStack?.loras || []),
    loader_globals: normalizeLoaderGlobals(defaultStack?.loader_globals || character?.loader_globals || {}),
    settings: normalizeSettings(prompt?.settings || {}),
    text_boxes: textBoxes.map((box) => structuredCloneCompat(box)),
    positive_prompt: String(positiveBox?.text ?? prompt?.positive ?? ""),
    negative_prompt: String(negativeBox?.text ?? prompt?.negative ?? ""),
    reference_image: referenceImage,
    fileimage_prefix: fileimagePrefix,
  };
}

function buildQueuedDoraLoaderStatePayload(character, loader = null, fallbackIndex = 0) {
  syncLegacyLoaderMirror(character);
  const slot = loader ? getDoraLoaderSlot(loader, fallbackIndex) : "default";
  const stack = findCharacterLoaderStack(character, slot, { allowFallback: false })
    || findCharacterLoaderStack(character, "default", { allowFallback: true })
    || defaultLoaderStack();
  const normalizedStack = normalizeLoaderStack({
    ...structuredCloneCompat(stack),
    slot,
    label: stack?.label || slot,
  });
  const globals = normalizeLoaderGlobals(normalizedStack.loader_globals || {});

  // Loader-only runtime state. Keep prompts, settings, seeds, text boxes,
  // thumbnails, reference images, and unrelated loader stacks out of the DoRA
  // loader's state_control payload so prompt-only queue wildcarding cannot
  // invalidate/reload LoRA patches.
  return {
    version: 2,
    kind: DORA_STATE_KIND,
    loader_stacks: [{
      slot: normalizedStack.slot,
      label: normalizedStack.label,
      loras: structuredCloneCompat(normalizedStack.loras || []),
      loader_globals: globals,
    }],
    loras: structuredCloneCompat(normalizedStack.loras || []),
    loader_globals: globals,
  };
}

function buildQueuedDoraLoaderControlPayload(character, loader = null, fallbackIndex = 0) {
  const state = buildQueuedDoraLoaderStatePayload(character, loader, fallbackIndex);
  return {
    version: 2,
    kind: STATE_MANAGER_CONTROL_KIND,
    state,
    loader_stacks: structuredCloneCompat(state.loader_stacks || []),
    loras: structuredCloneCompat(state.loras || []),
    loader_globals: structuredCloneCompat(state.loader_globals || {}),
  };
}

function mutateQueuedDoraLoaders(promptPayload, managerNode, character) {
  const controlled = getControlledNodes(managerNode).filter((node) => node && node !== managerNode);
  const controlledLoaders = controlled.filter(isDoraLoaderNode);
  const legacyLoaders = controlledLoaders.length ? [] : uniqueNodes(getOutputTargets(managerNode, OUTPUT_NAMES.lora)).filter(isDoraLoaderNode);
  const loaders = controlledLoaders.length ? controlledLoaders : legacyLoaders;
  if (!loaders.length) return 0;
  let changed = 0;
  for (const [index, loader] of loaders.entries()) {
    const loaderControlPayload = buildQueuedDoraLoaderControlPayload(character, loader, index);

    // state_control is the intended State Manager edge. During queued wildcarding,
    // keep using state_control, but replace the queued API input with a loader-only
    // control payload. The editor graph remains connected through state_control.
    changed += setQueuedInput(promptPayload, loader, "state_control", loaderControlPayload, { addIfMissing: true, syncWidget: false });
  }
  return changed;
}

function mutateQueuedStateTextBoxes(promptPayload, managerNode, prompt, characterId) {
  const controlled = getControlledNodes(managerNode).filter((node) => node && node !== managerNode);
  const textNodes = controlled.filter(isStateTextNode);
  let changed = 0;
  for (const [index, textNode] of textNodes.entries()) {
    const role = getStateTextRole(textNode);
    const slot = getStateTextSlot(textNode, role, `${role}_${textNode?.id ?? index + 1}`);
    const saved = findPromptTextBox(prompt, role, slot, { allowRoleFallback: false }) || findPromptTextBox(prompt, role, slot, { allowRoleFallback: true });
    if (!saved) {
      if (semanticBox(textNode) && queueOutputKeysForNode(promptPayload,textNode).length)
        throw stateManagerQueueBlocked("Selected queued preset has no semantic Text Box slot.");
      continue;
    }
    const value = String(saved.text ?? "");
    // Keep the submitted STRING link intact. The backend prompt bridge resolves
    // the authoritative persistent value and materializes downstream Impact
    // wildcard inputs server-side, after ComfyUI has serialized the graph.
    const queuedInputs = queueOutputKeysForNode(promptPayload,textNode).map(id=>promptPayload.output[id]?.inputs)
      .filter(inputs=>inputs && Array.isArray(inputs.state_control) &&
        queuedNodeAt(app.graph,inputs.state_control[0])===managerNode);
    if (!queuedInputs.length) continue;
    for (const inputs of queuedInputs) {
      if (Object.hasOwn(inputs,"text")) { inputs.text=value; changed++; }
    }
    const queuedOwner = boxOwner(textNode,managerNode);
    const actualKey = JSON.stringify([stateLibraryClient.userId, characterId ?? queuedOwner.c, prompt.id, role, slot]);
    if (boxDrafts.has(actualKey))
      throw stateManagerQueueBlocked("Selected queued preset has an unacknowledged draft. Save or discard it first.");
    for (const inputs of queuedInputs) if (inputs.semantic_snapshot || saved.semantic_document || semanticBox(textNode)) {
      const exact = findPromptTextBox(prompt, role, slot, {allowRoleFallback:false});
      if (!exact) throw stateManagerQueueBlocked("Selected queued preset has no semantic Text Box slot.");
      if (textNode.__semanticTrial && actualKey !== queuedOwner.key)
        throw stateManagerQueueBlocked("A policy trial belongs to the current preset. Disable preset wildcarding or discard the trial.");
      const snapshot = safeJsonParse(inputs.semantic_snapshot, {});
      inputs.semantic_snapshot = JSON.stringify({...snapshot,user:stateLibraryClient.userId,
        expected_box:boxValue(exact),workflow:textNode.properties?.semantic_workflow || {},
        trial_policy:textNode.__semanticTrial||undefined});
    }
  }
  return changed;
}

function mutateQueuedLegacyTextTargets(promptPayload, managerNode, prompt) {
  let changed = 0;
  const legacyTargets = [
    { targets: getOutputTargets(managerNode, OUTPUT_NAMES.positive), role: "positive", text: getPromptText(prompt, "positive", "default") },
    { targets: getOutputTargets(managerNode, OUTPUT_NAMES.negative), role: "negative", text: getPromptText(prompt, "negative", "default") },
  ];
  for (const group of legacyTargets) {
    for (const target of group.targets) {
      const inputName = target.inputName || (group.role === "negative" ? "negative" : "text");
      changed += setQueuedInput(promptPayload, target.node, inputName, String(group.text ?? ""), { addIfMissing: true, syncWidget: false });
      if (isImpactWildcardNode(target.node)) {
        changed += setQueuedInput(promptPayload, target.node, "wildcard_text", String(group.text ?? ""), { addIfMissing: true, syncWidget: false });
        changed += setQueuedInput(promptPayload, target.node, "populated_text", String(group.text ?? ""), { addIfMissing: true, syncWidget: false });
      }
    }
  }
  return changed;
}


function mutateQueuedSettingsNodes(promptPayload, managerNode, settingsSource) {
  const controlled = getControlledNodes(managerNode).filter((node) => node && node !== managerNode && !isDoraLoaderNode(node) && !isStateTextNode(node));
  const legacy = controlled.length ? [] : uniqueNodes([
    ...getOutputTargets(managerNode, OUTPUT_NAMES.settings),
  ]).filter((node) => node && node !== managerNode && !isDoraLoaderNode(node) && !isStateTextNode(node));
  const targets = controlled.length ? controlled : legacy;
  const settings = normalizeSettings(settingsSource || {});
  let changed = 0;
  for (const node of targets) {
    const snapshot = findSnapshotForNode(settings, node);
    if (snapshot?.widgets) {
      for (const [name, value] of Object.entries(snapshot.widgets)) {
        changed += setQueuedInput(promptPayload, node, String(name), value, { addIfMissing: false, syncWidget: false });
      }
    }
  }
  return changed;
}

function mutatePromptForStateManagers(promptPayload, queueIndex, total) {
  if (!promptPayload?.output) return 0;
  let changed = 0;
  const graphNodes = [...new Set(queuedNodeEntries(promptPayload).map(e=>e.node))];
  for (const node of graphNodes) {
    if (!isStateManagerNode(node)) continue;
    const widgets = getWidgets(node);
    const { state, uiState } = getCurrentState(node);
    const currentCharacterId = String(widgetValue(widgets.characterWidget, "") || "");
    const currentPromptId = String(widgetValue(widgets.promptWidget, "") || "");
    const { character, prompt } = selectQueuedCharacterAndPrompt(node, state, uiState, currentCharacterId, currentPromptId, queueIndex, total);
    if (!character || !prompt) continue;

    // State Manager Text Boxes are runtime-owned even in an ordinary queue with
    // no prompt/character wildcarding. Materialize their selected saved text into
    // the queued Text Box input while preserving downstream STRING links. The
    // backend prompt bridge owns final Impact wildcard materialization.
    changed += mutateQueuedStateTextBoxes(promptPayload, node, prompt, character.id);

    const hasQueueOverrides = !!(
      uiState.queue_prompt_wildcard
      || uiState.queue_character_wildcard
    );
    if (!hasQueueOverrides) {
      changed += setQueuedInput(
        promptPayload,
        node,
        UI_STATE_WIDGET,
        serializeQueuedUiStateIdentity(uiState, character.id, prompt.id),
        { addIfMissing: true, syncWidget: false },
      );
      continue;
    }

    changed += setQueuedStateManagerSelection(promptPayload, node, character.id, prompt.id);
    changed += setQueuedStateManagerRuntimeState(
      promptPayload,
      node,
      uiState,
      character.id,
      prompt.id,
      null,
      queueIndex,
      total,
    );
    changed += mutateQueuedDoraLoaders(promptPayload, node, character);
    changed += mutateQueuedLegacyTextTargets(promptPayload, node, prompt);
    changed += mutateQueuedSettingsNodes(promptPayload, node, normalizeSettings(prompt.settings));
  }
  return changed;
}


function getStateSeedWidget(node) {
  return widgetByExactName(node, "seed") || (node?.widgets || []).find((widget) => /seed/i.test(`${widget?.name ?? ""} ${widget?.label ?? ""}`)) || null;
}

function setStateSeedWidgetValue(node, value) {
  const widget = getStateSeedWidget(node);
  if (!widget) return false;
  return setNodeWidget(node, widget, normalizeSeedInteger(value, STATE_SEED_RANDOM));
}

function ensureStateSeedRandomRange(node) {
  node.properties = node.properties || {};
  const max = normalizeSeedInteger(node.properties.dora_state_seed_random_max ?? STATE_SEED_MAX, STATE_SEED_MAX);
  const min = normalizeSeedInteger(node.properties.dora_state_seed_random_min ?? 0, 0);
  node.properties.dora_state_seed_random_max = Math.max(min + 1, Math.min(STATE_SEED_MAX, max));
  node.properties.dora_state_seed_random_min = Math.max(0, Math.min(node.properties.dora_state_seed_random_max - 1, min));
}

function generateStateSeedRandom(node) {
  const seedWidget = getStateSeedWidget(node);
  ensureStateSeedRandomRange(node);
  const step = Math.max(1, Number(seedWidget?.options?.step || 1));
  const randomMin = Number(node.properties.dora_state_seed_random_min ?? 0);
  const randomMax = Number(node.properties.dora_state_seed_random_max ?? STATE_SEED_MAX);
  const randomRange = Math.max(1, (randomMax - randomMin) / (step / 10));
  for (let attempt = 0; attempt < 10; attempt++) {
    const seed = normalizeSeedInteger(Math.floor(Math.random() * randomRange) * (step / 10) + randomMin, 0);
    if (!STATE_SEED_SPECIALS.includes(seed)) return seed;
  }
  return 0;
}

function getStateSeedToUse(node) {
  const seedWidget = getStateSeedWidget(node);
  const inputSeed = normalizeSeedInteger(seedWidget?.value, STATE_SEED_RANDOM);
  let seedToUse = null;
  if (STATE_SEED_SPECIALS.includes(inputSeed)) {
    if (typeof node.__dsmLastSeed === "number" && !STATE_SEED_SPECIALS.includes(node.__dsmLastSeed)) {
      if (inputSeed === STATE_SEED_INCREMENT) seedToUse = node.__dsmLastSeed + 1;
      else if (inputSeed === STATE_SEED_DECREMENT) seedToUse = node.__dsmLastSeed - 1;
    }
    if (seedToUse == null || STATE_SEED_SPECIALS.includes(seedToUse)) seedToUse = generateStateSeedRandom(node);
  }
  return normalizeSeedInteger(seedToUse ?? inputSeed, STATE_SEED_RANDOM);
}

function updateStateSeedLastButton(node, seedToUse) {
  const seedWidget = getStateSeedWidget(node);
  const button = node.__dsmLastSeedButton;
  if (!button) return;
  if (seedToUse !== normalizeSeedInteger(seedWidget?.value, STATE_SEED_RANDOM)) {
    button.name = `♻️ ${seedToUse}`;
    button.label = button.name;
    button.disabled = false;
  } else {
    button.name = LAST_SEED_BUTTON_LABEL;
    button.label = LAST_SEED_BUTTON_LABEL;
    button.disabled = true;
  }
}

function findWorkflowNodeForStateSeed(promptPayload, node, promptId) {
  const workflowNodes = promptPayload?.workflow?.nodes;
  if (!Array.isArray(workflowNodes)) return null;
  const idText = String(promptId ?? node?.id ?? "");
  return workflowNodes.find((item) => String(item?.id) === idText)
    || workflowNodes.find((item) => String(item?.id) === String(node?.id ?? "") && hasAnyNodeClassOrTitle(node, [STATE_SEED_CLASS, STATE_SEED_DISPLAY_CLASS]))
    || null;
}

function mutatePromptForStateSeedNode(promptPayload, node) {
  if (!promptPayload || !node || !isStateSeedNode(node)) return false;
  const idCandidates = [String(node.id ?? "")];
  for (const key of Object.keys(promptPayload.output || {})) {
    if (key === String(node.id ?? "") || key.endsWith(`:${node.id}`)) idCandidates.push(key);
  }
  let changed = false;
  const seedToUse = getStateSeedToUse(node);
  for (const promptId of [...new Set(idCandidates)]) {
    const outputNode = promptPayload.output?.[promptId];
    const outputInputs = outputNode?.inputs;
    if (!outputInputs || !Object.prototype.hasOwnProperty.call(outputInputs, "seed")) continue;
    outputInputs.seed = seedToUse;

    const workflowNode = findWorkflowNodeForStateSeed(promptPayload, node, promptId);
    const seedWidget = getStateSeedWidget(node);
    const seedWidgetIndex = seedWidget ? (node.widgets || []).indexOf(seedWidget) : 0;
    if (workflowNode) {
      if (Array.isArray(workflowNode.widgets_values) && seedWidgetIndex >= 0) {
        workflowNode.widgets_values[seedWidgetIndex] = seedToUse;
      }
      if (workflowNode.widgets_values_named && typeof workflowNode.widgets_values_named === "object") {
        workflowNode.widgets_values_named.seed = seedToUse;
      }
    }

    changed = true;
  }
  if (changed) {
    node.__dsmLastSeed = seedToUse;
    updateStateSeedLastButton(node, seedToUse);
  }
  return changed;
}

function mutatePromptForStateSeeds(promptPayload) {
  if (!promptPayload?.output) return 0;
  let changed = 0;
  const graphNodes = app?.graph?._nodes || [];
  for (const node of graphNodes) {
    if (mutatePromptForStateSeedNode(promptPayload, node)) changed += 1;
  }
  return changed;
}

function initializeStateSeedNode(node) {
  if (node.__dsmStateSeedInitialized) return;
  node.__dsmStateSeedInitialized = true;
  node.serialize_widgets = true;
  ensureStateSeedRandomRange(node);

  const seedWidget = getStateSeedWidget(node);
  if (seedWidget) {
    seedWidget.options = seedWidget.options || {};
    seedWidget.options.min = STATE_SEED_MIN;
    seedWidget.options.max = STATE_SEED_MAX;
    seedWidget.options.step = seedWidget.options.step || 1;
    if (seedWidget.value == null) seedWidget.value = STATE_SEED_RANDOM;
  }

  for (let i = (node.widgets || []).length - 1; i >= 0; i--) {
    if (String(node.widgets[i]?.name ?? "") === "control_after_generate") node.widgets.splice(i, 1);
  }

  if (!node.__dsmStateSeedButtonsAdded) {
    node.__dsmStateSeedButtonsAdded = true;
    node.addWidget?.("button", "🎲 Randomize Each Time", "", () => {
      setStateSeedWidgetValue(node, STATE_SEED_RANDOM);
    }, { serialize: false });
    node.addWidget?.("button", "🎲 New Fixed Random", "", () => {
      setStateSeedWidgetValue(node, generateStateSeedRandom(node));
    }, { serialize: false });
    node.__dsmLastSeedButton = node.addWidget?.("button", LAST_SEED_BUTTON_LABEL, "", () => {
      if (typeof node.__dsmLastSeed === "number") setStateSeedWidgetValue(node, node.__dsmLastSeed);
      if (node.__dsmLastSeedButton) {
        node.__dsmLastSeedButton.name = LAST_SEED_BUTTON_LABEL;
        node.__dsmLastSeedButton.label = LAST_SEED_BUTTON_LABEL;
        node.__dsmLastSeedButton.disabled = true;
      }
    }, { width: 50, serialize: false });
    if (node.__dsmLastSeedButton) node.__dsmLastSeedButton.disabled = true;
  }

  chainNodeCallback(node, "onPropertyChanged", function (property, value) {
    if (property === "dora_state_seed_random_min" || property === "dora_state_seed_random_max") ensureStateSeedRandomRange(node);
    return true;
  });
}

// Older queued workflow snapshots updated the positional value but left the named
// value at -1/-2/-3. Newer ComfyUI frontends restore named values by default.
function recoverLegacyQueuedStateSeed(node, serializedNode) {
  const seedWidget = getStateSeedWidget(node);
  const index = (node?.widgets || []).indexOf(seedWidget);
  const namedSeed = serializedNode?.widgets_values_named?.seed;
  const positionalSeed = index >= 0 && Array.isArray(serializedNode?.widgets_values)
    ? serializedNode.widgets_values[index]
    : undefined;
  if (!seedWidget || !STATE_SEED_SPECIALS.includes(namedSeed)
    || !Number.isSafeInteger(positionalSeed) || positionalSeed < 0 || positionalSeed > STATE_SEED_MAX
    || normalizeSeedInteger(seedWidget.value, STATE_SEED_RANDOM) !== namedSeed) {
    return false;
  }
  return setStateSeedWidgetValue(node, positionalSeed);
}

function patchStateSeedNodeDef(nodeType) {
  if (nodeType.prototype.__dsmStateSeedPatched) return;
  nodeType.prototype.__dsmStateSeedPatched = true;
  nodeType["@dora_state_seed_random_min"] = { type: "number" };
  nodeType["@dora_state_seed_random_max"] = { type: "number" };

  const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
  nodeType.prototype.onNodeCreated = function () {
    const result = originalOnNodeCreated?.apply(this, arguments);
    initializeStateSeedNode(this);
    return result;
  };

  const originalOnConfigure = nodeType.prototype.onConfigure;
  nodeType.prototype.onConfigure = function (serializedNode) {
    const result = originalOnConfigure?.apply(this, arguments);
    initializeStateSeedNode(this);
    recoverLegacyQueuedStateSeed(this, serializedNode);
    return result;
  };
}

function installStateSeedQueuePatch() {
  if (api.__dsmStateSeedQueuePatchInstalled || typeof api.queuePrompt !== "function") return;
  api.__dsmStateSeedQueuePatchInstalled = true;

  if (!app.__dsmQueueSessionPatchInstalled && typeof app.queuePrompt === "function") {
    app.__dsmQueueSessionPatchInstalled = true;
    const originalAppQueuePrompt = app.queuePrompt;
    app.queuePrompt = async function (number, batchCount, ...args) {
      startDsmQueueSession(number, batchCount);
      const startedAt = dsmQueueSession.startedAt;
      try {
        return await originalAppQueuePrompt.apply(this, [number, batchCount, ...args]);
      } finally {
        finishDsmQueueSession(startedAt);
      }
    };
  }

  const originalQueuePrompt = api.queuePrompt;
  api.queuePrompt = async function (index, promptPayload, ...args) {
    const queueIndex = nextDsmQueueIndex(index);
    const total = Math.max(1, dsmQueueSession.total || 1);
    try {
      mutatePromptForStateSeeds(promptPayload);
      await prepareStateManagerQueuePayload(promptPayload, queueIndex, total);
    } catch (err) {
      console.warn(`[${EXT_NAME}] failed to resolve State Manager queue values before queue`, err);
      if (String(err?.code || "").startsWith("DSM_")) throw err;
      if (queuedNodeEntries(promptPayload).some(e=>isStateTextNode(e.node)&&semanticBox(e.node)))
        throw stateManagerQueueBlocked(err.message);
    }
    const receipts = [...new Set(queuedNodeEntries(promptPayload).map(e=>e.node))]
      .filter(n=>n.__center).map(n=>n.__center.receipt?.()).filter(Boolean);
    const response = await originalQueuePrompt.apply(this, [index, promptPayload, ...args]);
    if (response?.prompt_id) for (const receive of receipts) receive(response.prompt_id);
    return response;
  };
}

function initializeStateTextNode(node) {
  if (node.__dsmStateTextInitialized) return;
  node.__dsmStateTextInitialized = true;
  mountCenter(node);

  const sync = () => {
    try {
      syncStateTextNodeDownstream(node);
    } catch (err) {
      console.warn(`[${EXT_NAME}] failed to sync State Manager Text Box downstream widgets`, err);
    }
  };

  chainNodeCallback(node, "onWidgetChanged", function (name, value, oldValue, widget) {
    const widgetName = String(name ?? widget?.name ?? "").toLowerCase();
    if (widgetName === "role" || widgetName === STATE_TEXT_SLOT_WIDGET) restoreBox(node);
    if (widgetName === "text" || widgetName === "role" || widgetName === STATE_TEXT_SLOT_WIDGET) sync();
  });

  chainNodeCallback(node, "onAdded", function () {
    queueMicrotask(() => { if (node.graph) { mountCenter(node); restoreBox(node); } });
  });
  chainNodeCallback(node, "onConnectionsChange", function (type, index) {
    if (type !== 2 && node.inputs?.[index]?.name === "state_control") queueMicrotask(() => restoreBox(node));
    if (type === 2 && (index === 1 || index === 2))
      queueMicrotask(() => node.__center?.ensureLinked());
    sync();
  });

  const textWidget = widgetByExactName(node, "text");
  if (textWidget && !textWidget.__dsmStateTextBeforeQueued) {
    textWidget.__dsmStateTextBeforeQueued = true;
    const originalBeforeQueued = textWidget.beforeQueued;
    textWidget.beforeQueued = function () {
      const result = originalBeforeQueued?.apply(this, arguments);
      sync();
      return result;
    };
  }

  requestAnimationFrame(sync);
}

function patchStateTextNodeDef(nodeType) {
  if (nodeType.prototype.__dsmStateTextPatched) return;
  nodeType.prototype.__dsmStateTextPatched = true;

  const originalOnNodeCreated = nodeType.prototype.onNodeCreated;
  nodeType.prototype.onNodeCreated = function () {
    const result = originalOnNodeCreated?.apply(this, arguments);
    initializeStateTextNode(this);
    return result;
  };

  const originalOnConfigure = nodeType.prototype.onConfigure;
  nodeType.prototype.onConfigure = function () {
    const result = originalOnConfigure?.apply(this, arguments);
    initializeStateTextNode(this);
    requestAnimationFrame(() => { restoreBox(this, undefined, true); syncStateTextNodeDownstream(this); });
    return result;
  };
}

function maybeInjectWidgetInput(nodeData) {
  const name = nodeData?.name ?? "";
  const displayName = nodeData?.display_name ?? "";
  if (![name, displayName].some((value) => value === NODE_CLASS || value === LEGACY_NODE_CLASS)) return;
  const required = nodeData?.input?.required;
  if (!required || required[CUSTOM_WIDGET_INPUT]) return;
  nodeData.input.required = { ...required, [CUSTOM_WIDGET_INPUT]: [CUSTOM_WIDGET_TYPE, {}] };
}

installLoaderStateSyncApi();
installStateManagerPromptIntegrationApi();
void loadPromptTransportProvider();

app.registerExtension({
  name: EXT_NAME,

  getCustomWidgets() {
    return {
      [CUSTOM_WIDGET_TYPE](node, inputName) {
        ensureStyles();
        if (node.__dsmWidget) return { widget: node.__dsmWidget, minHeight: MIN_WIDGET_HEIGHT, minWidth: MIN_NODE_WIDTH };
        const root = document.createElement("div");
        node.__dsm = {
          root,
          renderFrame: 0,
          postLoadSyncFrame: 0,
          state: null,
          uiState: null,
          libraryMode: "presets",
          searchQuery: "",
          scrollPositions: {},
          focusLibrarySelection: false,
          libraryElement: null,
          libraryKey: "",
        };
        const widget = node.addDOMWidget(inputName, CUSTOM_WIDGET_TYPE, root, {
          getMinHeight: () => MIN_WIDGET_HEIGHT,
          getHeight: () => "100%",
          onDraw: (domWidget) => syncDomWidgetSize(node, domWidget),
          afterResize: (domWidgetNode) => syncDomWidgetSize(domWidgetNode, widget),
          serialize: false,
        });
        widget.serialize = false;
        syncDomWidgetSize(node, widget);
        initializeNode(node, widget);
        return { widget, minHeight: MIN_WIDGET_HEIGHT, minWidth: MIN_NODE_WIDTH };
      },
    };
  },

  nodeCreated(node) {
    if (!isStateManagerNode(node)) return;
    node.__dsmScheduleNewNodeLibraryLoad?.();
  },

  loadedGraphNode(node) {
    if (!isStateManagerNode(node)) return;
    node.__dsmLoadedGraphSeen = true;
    node.__dsmLoadConfiguredLibrary?.();
  },

  async beforeRegisterNodeDef(nodeType, nodeData) {
    installStateSeedQueuePatch();
    maybeInjectWidgetInput(nodeData);
    if (isStateTextNodeDef(nodeData, nodeType)) patchStateTextNodeDef(nodeType);
    if (isStateSeedNodeDef(nodeData, nodeType)) patchStateSeedNodeDef(nodeType);
    if (!isTargetNode(nodeData, nodeType)) return;
    const originalOnSerialize = nodeType.prototype.onSerialize;
    nodeType.prototype.onSerialize = function (o) {
      const result = originalOnSerialize?.apply(this, arguments);
      try {
        const widgets = getWidgets(this);
        const snapshot = getCurrentState(this);
        const binding = serializeBinding();
        const serializedState = this.__dsmPendingLegacyState
          ? serializeState(this.__dsmPendingLegacyState)
          : binding;
        const workflowUiState = serializeWorkflowUiState(snapshot.uiState);
        const liveSelection = normalizeSelectionIdentity(
          widgetValue(widgets.characterWidget, ""),
          widgetValue(widgets.promptWidget, ""),
        );
        const authoritativeSelection = authoritativeSelectionIdentity(this);
        const selection = authoritativeSelection || liveSelection;
        setWidgetValue(widgets.stateWidget, binding);
        const distributionSafe = distributionSafeSelectionEnabled(this, o);
        o.properties = o.properties || {};
        if (distributionSafe) {
          // Distribution-safe serialization may migrate an already-authoritative
          // live selection into browser-local storage, but it must never create a
          // local default binding from unresolved constructor widgets.
          if (authoritativeSelection) {
            writeSelectionMirror(
              this,
              authoritativeSelection.characterId,
              authoritativeSelection.promptId,
            );
          }
          delete o.properties[SELECTION_MIRROR_PROPERTY];
          const localBinding = this.properties?.[LOCAL_SELECTION_BINDING_PROPERTY];
          if (localBinding) o.properties[LOCAL_SELECTION_BINDING_PROPERTY] = localBinding;
        } else {
          o.properties[SELECTION_MIRROR_PROPERTY] = {
            version: 1,
            character_id: selection.characterId || "default_character",
            prompt_id: selection.promptId || "default_prompt",
          };
        }
        delete o.properties.dora_state_manager;
        delete o.properties.dora_state_manager_backup_node_uid;
        if (this.properties) {
          delete this.properties.dora_state_manager;
          delete this.properties.dora_state_manager_backup_node_uid;
        }
        if (app?.graph?.extra) delete app.graph.extra.dora_state_manager_backup_workflow_id;
        const values = Array.isArray(o.widgets_values) ? o.widgets_values : null;
        const named = o.widgets_values_named && typeof o.widgets_values_named === "object"
          ? o.widgets_values_named
          : null;
        for (const [widget, value] of [
          [widgets.stateWidget, serializedState],
          [widgets.uiStateWidget, workflowUiState],
          [
            widgets.characterWidget,
            distributionSafe ? "default_character" : (selection.characterId || "default_character"),
          ],
          [
            widgets.promptWidget,
            distributionSafe ? "default_prompt" : (selection.promptId || "default_prompt"),
          ],
        ]) {
          const index = (this.widgets || []).indexOf(widget);
          if (values && index >= 0) values[index] = value;
          if (named && widget?.name) named[widget.name] = value;
        }
      } catch (err) {
        console.warn(`[${EXT_NAME}] serialize sync failed`, err);
      }
      return result;
    };
  },
});
