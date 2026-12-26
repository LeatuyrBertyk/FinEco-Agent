/**
 * FinEco Agent — Alpine.js + HTMX + EventSource SSE Frontend Controller
 */

function finecoApiUrl(path) {
  if (!path || typeof path !== "string") return path;
  if (
    /^https?:\/\//i.test(path) ||
    path.startsWith("data:") ||
    path.startsWith("blob:")
  ) {
    return path;
  }
  const resolver = window.__FINECO_RESOLVE_API_URL__;
  if (typeof resolver === "function") {
    return resolver(path);
  }
  return path;
}

const PIPELINE_STEPS = [
  { key: "input", num: 1, label: "Input", stages: ["INPUT", "INGESTING"] },
  { key: "planning", num: 2, label: "Planning", stages: ["PLANNING"] },
  { key: "research", num: 3, label: "Research", stages: ["RESEARCH"] },
  {
    key: "outline",
    num: 4,
    label: "Outline",
    stages: ["AWAITING_OUTLINE_APPROVAL"],
  },
  { key: "drafting", num: 5, label: "Drafting", stages: ["DRAFTING"] },
  { key: "export", num: 6, label: "Export", stages: ["EXPORTING", "EXPORTED"] },
];

const STAGE_STEP_INDEX = {
  INPUT: 0,
  INGESTING: 0,
  PLANNING: 1,
  RESEARCH: 2,
  AWAITING_OUTLINE_APPROVAL: 3,
  DRAFTING: 4,
  EXPORTING: 5,
  EXPORTED: 6,
  FAILED: -1,
};

const RUNNING_STAGES = new Set([
  "INGESTING",
  "PLANNING",
  "RESEARCH",
  "DRAFTING",
  "EXPORTING",
]);

const PANE_STORAGE_KEY = "fineco_agent_pane_widths_v4";
const SPLIT_EDITOR_STORAGE_KEY = "fineco_split_editor_left_pct_v2";
const DEFAULT_LEFT_WIDTH = 248;
const DEFAULT_CENTER_RATIO = 0.36;
const DEFAULT_SPLIT_EDITOR_LEFT_PCT = 52;
const DEFAULT_PANE_WIDTHS = { left: DEFAULT_LEFT_WIDTH, center: 420 };
const PANE_LIMITS = {
  leftMin: 228,
  leftMax: 400,
  centerMin: 320,
  centerMax: 760,
  rightMin: 460,
};

function typstPreviewViewer(config = {}) {
  return {
    viewerId: config.viewerId || "main",
    mode: config.mode || "main",
    projectId: "",
    pages: [],
    pageCount: 0,
    version: "",
    pdfUrl: "",
    compileMs: 0,
    currentPage: 1,
    pageInput: "1",
    zoomMode: "fit",
    zoom: 1.0,
    expanded: false,
    twoPageMode: false,
    _observer: null,
    _visibilityMap: {},
    _isProgrammaticScroll: false,
    _programmaticTimer: null,
    _onPreviewUpdated: null,
    _onCollapseAll: null,

    init() {
      const initial = this.previewManifest;
      if (initial && (initial.project_id || (initial.pages && initial.pages.length))) {
        this.applyManifest(initial, { forceReset: true });
      }

      this._onPreviewUpdated = (evt) => {
        if (evt && evt.detail) {
          this.applyManifest(evt.detail);
        }
      };
      this._onCollapseAll = () => {
        if (this.expanded) {
          this.setExpanded(false);
        }
      };
      window.addEventListener("fineco-preview-updated", this._onPreviewUpdated);
      window.addEventListener("fineco-preview-collapse-all", this._onCollapseAll);

      this.$nextTick(() => {
        this.setupIntersectionObserver();
      });
    },

    destroy() {
      if (this._observer) {
        this._observer.disconnect();
        this._observer = null;
      }
      if (this._programmaticTimer) {
        clearTimeout(this._programmaticTimer);
        this._programmaticTimer = null;
      }
      if (this._onPreviewUpdated) {
        window.removeEventListener("fineco-preview-updated", this._onPreviewUpdated);
      }
      if (this._onCollapseAll) {
        window.removeEventListener("fineco-preview-collapse-all", this._onCollapseAll);
      }
    },

    get hasPages() {
      return Array.isArray(this.pages) && this.pages.length > 0;
    },

    get zoomLabel() {
      if (this.zoomMode === "fit") return "Fit";
      return `${Math.round(this.zoom * 100)}%`;
    },

    get pageFrameStyle() {
      if (this.zoomMode === "fit") return {};
      const pct = Math.round(this.zoom * 100);
      return { width: `${pct}%`, maxWidth: "none" };
    },

    applyManifest(manifest, { forceReset = false } = {}) {
      const nextProjectId = String(manifest?.project_id || "");
      const nextPages = Array.isArray(manifest?.pages) ? [...manifest.pages] : [];
      const nextCount = Number(manifest?.page_count || nextPages.length || 0);
      const nextVersion = String(manifest?.version || "");
      const nextPdfUrl = String(manifest?.pdf_url || "");
      const nextCompileMs = Number(manifest?.compile_ms || 0);

      const stage = this.$refs.stage;
      const sameProject =
        !forceReset &&
        Boolean(nextProjectId) &&
        nextProjectId === this.projectId &&
        this.pages.length > 0;

      const savedScrollTop = sameProject && stage ? stage.scrollTop : 0;
      const savedScrollLeft = sameProject && stage ? stage.scrollLeft : 0;
      const savedPage = sameProject ? this.currentPage : 1;

      this.projectId = nextProjectId;
      this.pages = nextPages;
      this.pageCount = nextCount;
      this.version = nextVersion;
      this.pdfUrl = nextPdfUrl;
      this.compileMs = nextCompileMs;

      if (!sameProject) {
        this.currentPage = 1;
        this.pageInput = "1";
      } else {
        const clampedPage = Math.max(1, Math.min(savedPage, Math.max(1, nextCount)));
        this.currentPage = clampedPage;
        this.pageInput = String(clampedPage);
      }

      this.$nextTick(() => {
        this.setupIntersectionObserver();
        const stageEl = this.$refs.stage;
        if (!stageEl) return;
        if (!sameProject) {
          stageEl.scrollTop = 0;
          stageEl.scrollLeft = 0;
          return;
        }
        const restoreScroll = () => {
          const maxScroll = Math.max(0, stageEl.scrollHeight - stageEl.clientHeight);
          stageEl.scrollTop = Math.min(savedScrollTop, maxScroll);
          stageEl.scrollLeft = savedScrollLeft;
        };
        restoreScroll();
        window.requestAnimationFrame(restoreScroll);
      });
    },

    setupIntersectionObserver() {
      if (this._observer) {
        this._observer.disconnect();
        this._observer = null;
      }
      this._visibilityMap = {};

      const stage = this.$refs.stage;
      if (!stage || !this.hasPages || typeof IntersectionObserver === "undefined") {
        return;
      }

      const frames = stage.querySelectorAll("[data-page-num]");
      if (!frames.length) return;

      this._observer = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            const pageNum = Number(entry.target.getAttribute("data-page-num") || 0);
            if (pageNum > 0) {
              this._visibilityMap[pageNum] = entry.isIntersecting
                ? entry.intersectionRatio
                : 0;
            }
          }
          if (this._isProgrammaticScroll) return;

          let bestPage = this.currentPage;
          let bestRatio = -1;
          for (const [k, ratio] of Object.entries(this._visibilityMap)) {
            const num = Number(k);
            if (ratio > bestRatio || (ratio === bestRatio && ratio > 0 && num < bestPage)) {
              bestRatio = ratio;
              bestPage = num;
            }
          }
          if (bestRatio > 0 && bestPage !== this.currentPage) {
            this.currentPage = bestPage;
            this.pageInput = String(bestPage);
          }
        },
        {
          root: stage,
          threshold: [0, 0.1, 0.25, 0.5, 0.75, 1.0],
        },
      );

      frames.forEach((el) => this._observer.observe(el));
    },

    goToPage(rawNum) {
      if (!this.hasPages) return;
      const total = Math.max(1, this.pageCount);
      const parsed = Math.max(1, Math.min(total, Number.parseInt(rawNum, 10) || 1));
      this.currentPage = parsed;
      this.pageInput = String(parsed);

      const stage = this.$refs.stage;
      if (!stage) return;
      const target = stage.querySelector(`[data-page-num="${parsed}"]`);
      if (!target) return;

      this._isProgrammaticScroll = true;
      if (this._programmaticTimer) {
        clearTimeout(this._programmaticTimer);
      }
      const targetTop = Math.max(0, target.offsetTop - 10);
      stage.scrollTo({ top: targetTop, behavior: "smooth" });
      this._programmaticTimer = setTimeout(() => {
        this._isProgrammaticScroll = false;
      }, 420);
    },

    prevPage() {
      if (this.currentPage > 1) {
        this.goToPage(this.currentPage - 1);
      }
    },

    nextPage() {
      if (this.currentPage < this.pageCount) {
        this.goToPage(this.currentPage + 1);
      }
    },

    commitPageInput() {
      const parsed = Number.parseInt(String(this.pageInput || "").trim(), 10);
      if (Number.isNaN(parsed)) {
        this.pageInput = String(this.currentPage);
        return;
      }
      this.goToPage(parsed);
    },

    setFitWidth() {
      this.zoomMode = "fit";
      this.zoom = 1.0;
    },

    zoomIn() {
      this.zoomMode = "custom";
      this.zoom = Math.min(2.2, Math.round((this.zoom + 0.15) * 100) / 100);
    },

    zoomOut() {
      this.zoomMode = "custom";
      this.zoom = Math.max(0.5, Math.round((this.zoom - 0.15) * 100) / 100);
    },

    toggleExpand() {
      this.setExpanded(!this.expanded);
    },

    setExpanded(flag) {
      const next = Boolean(flag);
      if (this.expanded === next) return;
      this.expanded = next;
      if (!next) {
        this.twoPageMode = false;
      }
      window.dispatchEvent(
        new CustomEvent("fineco-preview-expand-state", {
          detail: { viewerId: this.viewerId, expanded: next },
        }),
      );
      this.$nextTick(() => {
        this.setupIntersectionObserver();
      });
    },

    toggleTwoPage() {
      if (!this.expanded) return;
      this.twoPageMode = !this.twoPageMode;
      this.$nextTick(() => {
        this.setupIntersectionObserver();
      });
    },
  };
}

function defaultProfileObject() {
  return {
    profile_name: "Standard Academic Professor",
    domain_mode: "economics_business",
    citation_style: "APA 7th",
    tone: "formal_academic",
    enforce_academic_markdown_skill: true,
    voice_sample: "",
    source_priority: {
      require_local_slides_for_definitions: true,
      min_recent_peer_reviewed: 5,
      recent_years_window: 5,
    },
    structural_preferences: {
      require_counter_arguments: true,
      person_perspective: "third_person",
      visual_density: "medium",
    },
    banned_phrases: [
      "delve into",
      "in today's fast-paced world",
      "in conclusion, it is clear",
      "trong thế giới hiện đại ngày nay",
      "không thể phủ nhận rằng",
    ],
    rubric_criteria: [
      {
        criterion: "Conceptual Accuracy & Slide Grounding",
        weight_percent: 30,
        must_have_evidence:
          "Accurate definitions anchored to course slides or textbooks",
      },
      {
        criterion: "Critical Analysis & Evidence Depth",
        weight_percent: 35,
        must_have_evidence:
          "Peer-reviewed evidence with explicit counter-arguments",
      },
      {
        criterion: "Structure, Coherence & Visual Support",
        weight_percent: 20,
        must_have_evidence:
          "Clear thesis progression with integrated figures or charts",
      },
      {
        criterion: "Citation Integrity & Academic Tone",
        weight_percent: 15,
        must_have_evidence:
          "Verified bibliography entries with zero AI clichés",
      },
    ],
  };
}

function scholarApp() {
  return {
    // Global metadata & navigation
    steps: PIPELINE_STEPS,
    citationStyles: ["APA 7th", "IEEE", "Chicago", "Harvard"],
    citationStyleOptions: [
      {
        value: "APA 7th",
        label: "APA 7th",
        meta: "Author-Date · Finance, Economics & Management",
      },
      {
        value: "IEEE",
        label: "IEEE",
        meta: "Numeric [1] · Engineering & Quantitative",
      },
      {
        value: "Chicago",
        label: "Chicago",
        meta: "Author-Date · Academic Research",
      },
      {
        value: "Harvard",
        label: "Harvard",
        meta: "Author-Date · Business & Policy",
      },
    ],
    languageOptions: [
      { value: "vi", label: "Vietnamese (vi)", badge: "VI" },
      { value: "en", label: "English (en)", badge: "EN" },
    ],
    sourceTypeOptions: [
      { value: "book", label: "Book / Textbook", badge: "@book" },
      { value: "article", label: "Journal Article", badge: "@article" },
      {
        value: "report",
        label: "Financial / Macro Report",
        badge: "@techreport",
      },
      { value: "slides", label: "Lecture Slides", badge: "@misc" },
      { value: "dataset", label: "Dataset / Spreadsheet", badge: "@misc" },
      { value: "misc", label: "Other", badge: "@misc" },
    ],
    toneOptions: [
      { value: "formal_academic", label: "Formal Academic" },
      { value: "analytical_critical", label: "Analytical Critical" },
      { value: "practical_applied", label: "Practical Applied" },
    ],
    domainModeOptions: [
      { value: "economics_business", label: "Finance, Economics & Management" },
      { value: "general_academic", label: "General Academic Research" },
    ],

    // Projects & active workspace state
    projects: [],
    activeProjectId: "",
    activeProject: null,
    profile: defaultProfileObject(),
    presets: [],
    builtinPresets: [],
    showAuthoringSkillPreview: false,
    authoringSkillContent: "",
    authoringSkillLoadedDomain: "",
    isLoadingAuthoringSkill: false,
    selectedPresetId: "",
    outline: null,
    executionPlan: null,
    researchNotes: [],
    bibtexEntries: [],
    assetCatalog: { project_id: "", assets: [] },
    tabularSummaries: [],
    extractedTables: [],
    quantResults: null,
    sourceMetadata: {},
    assetCacheBust: Date.now(),

    // Agentic Harness Observability, Approval Gate, Memory & Skills state
    observability: {
      total_tokens: 0,
      tokens_in: 0,
      tokens_out: 0,
      cached_tokens: 0,
      cache_hit_ratio_pct: 0,
      tool_calls: 0,
      tool_errors: 0,
      verifier_runs: 0,
      verifier_blocks: 0,
      verifier_self_repairs: 0,
      injection_blocks: 0,
      pending_approvals: 0,
      recent_spans: [],
    },
    pendingApprovals: [],
    projectMemory: { session_memory: [], long_term_memory: [] },
    skillsCatalog: [],
    isLoadingHarnessPanels: false,

    // Source Bibliographic Metadata Modal state
    showSourceMetaModal: false,
    isSavingSourceMeta: false,
    sourceMetaForm: {
      filename: "",
      cite_key: "",
      authors: "",
      year: "",
      title: "",
      publisher_or_journal: "",
      source_type: "book",
    },

    // Manual Figure Replacement & Fullscreen Split Editor (Phase 18) state
    isReplacingFigure: false,
    editingDraftSectionId: "",
    draftEditBuffer: "",
    isSavingDraft: false,
    splitEditor: {
      open: false,
      loading: false,
      language: "vi",
      sections: [],
      citations: [],
      figures: [],
      activeSectionId: "",
      content: "",
      buffers: {},
      savedBuffers: {},
      isDirty: false,
      isSaving: false,
      isNormalizing: false,
      isRefining: false,
      isUploadingFigure: false,
      leftPct: DEFAULT_SPLIT_EDITOR_LEFT_PCT,
      resizing: false,
      _resizeCleanup: null,
      pdfUrl: "",
      hasMd: false,
      hasDocx: false,
      showCitationPopover: false,
      citationQuery: "",
      citationPage: "",
      showImagePopover: false,
      showTablePopover: false,
      tableBuilder: {
        rows: 3,
        cols: 3,
        hoverRows: 0,
        hoverCols: 0,
        caption: "",
      },
      uploadFigureCaption: "",
      historyBySection: {},
      historyVersion: 0,
      lastCursor: { start: 0, end: 0 },
      _applyingProgrammaticEdit: false,
      showSelectionMenu: false,
      selection: { start: 0, end: 0, text: "", wordCount: 0 },
      customRefineInstruction: "",
      refineResult: null,
      verifierChecked: false,
      verifierPassed: true,
      verifierIssues: [],
      showVerifierIssues: false,
    },

    // Unified Models & API Key Modal state
    showApiKeyModal: false,
    isSavingApiKeys: false,
    showOpenAiCompatFields: false,
    showLegacyProseFields: false,
    showFallbackModels: false,
    apiKeyStatus: {
      configured: true,
      gemini_configured: false,
      gemini_key_count: 0,
      gemini_keys_masked: [],
      openai_compat_configured: false,
      openai_compat_base_url: "",
      openai_compat_model: "",
      openai_compat_api_key_masked: "",
      nine_router_base_url:
        window.__SCHOLAR_MODEL_CONFIG__?.nine_router_base_url ||
        "http://localhost:20128/v1",
      nine_router_api_key:
        window.__SCHOLAR_MODEL_CONFIG__?.nine_router_api_key || "9router",
      hermes_prose_model:
        window.__SCHOLAR_MODEL_CONFIG__?.hermes_prose_model ||
        "nousresearch/hermes-3-llama-3.1-70b",
      use_9router_for_prose:
        window.__SCHOLAR_MODEL_CONFIG__?.use_9router_for_prose !== undefined
          ? Boolean(window.__SCHOLAR_MODEL_CONFIG__.use_9router_for_prose)
          : true,
      source: "none",
    },
    apiKeyForm: {
      gemini_api_keys: "",
      openai_compat_base_url: "",
      openai_compat_api_key: "",
      openai_compat_model: "",
      nine_router_base_url:
        window.__SCHOLAR_MODEL_CONFIG__?.nine_router_base_url ||
        "http://localhost:20128/v1",
      nine_router_api_key:
        window.__SCHOLAR_MODEL_CONFIG__?.nine_router_api_key || "9router",
      hermes_prose_model:
        window.__SCHOLAR_MODEL_CONFIG__?.hermes_prose_model ||
        "nousresearch/hermes-3-llama-3.1-70b",
      use_9router_for_prose:
        window.__SCHOLAR_MODEL_CONFIG__?.use_9router_for_prose !== undefined
          ? Boolean(window.__SCHOLAR_MODEL_CONFIG__.use_9router_for_prose)
          : true,
    },
    // 9Router (Hermes Prose Engine) live model discovery state
    nineRouterModels: [],
    nineRouterModelDetails: [],
    nineRouterSearch: "",
    isLoading9RouterModels: false,
    nineRouterStatus: {
      checked: false,
      connected: false,
      error: "",
      base_url: "",
    },
    showHeaderModelTooltip: false,
    drafts: [],
    criticLogs: [],
    logs: [],
    exports: {
      pdf: false,
      md: false,
      bib: false,
      typ: false,
      tex: false,
      latex_zip: false,
      docx: false,
    },
    typstAvailable: true,
    typstInstallInstructions: "",
    auditSummary: {
      citations_verified: 0,
      citations_total: 0,
      rubric_match: null,
      style_passed: null,
    },

    // Dynamic Gemini model routing & selector popover
    showModelPopover: false,
    availableModels: [],
    excludedModels: [],
    modelsVerifiedUsable: false,
    modelDetails: [],
    modelsCached: false,
    modelsError: "",
    isLoadingModels: false,
    isSavingModels: false,
    modelConfig: {
      model_fast:
        window.__SCHOLAR_MODEL_CONFIG__?.model_fast || "gemini-2.5-flash",
      model_smart:
        window.__SCHOLAR_MODEL_CONFIG__?.model_smart || "gemini-2.5-flash",
      model_fallbacks: Array.isArray(
        window.__SCHOLAR_MODEL_CONFIG__?.model_fallbacks,
      )
        ? [...window.__SCHOLAR_MODEL_CONFIG__.model_fallbacks]
        : [],
      model_data_code:
        window.__SCHOLAR_MODEL_CONFIG__?.model_data_code ||
        window.__SCHOLAR_MODEL_CONFIG__?.model_fast ||
        "gemini-2.5-flash",
      model_prose_writer:
        window.__SCHOLAR_MODEL_CONFIG__?.model_prose_writer ||
        window.__SCHOLAR_MODEL_CONFIG__?.model_smart ||
        "gemini-2.5-flash",
      prose_writer_base_url:
        window.__SCHOLAR_MODEL_CONFIG__?.prose_writer_base_url || "",
      prose_writer_api_key_configured: Boolean(
        window.__SCHOLAR_MODEL_CONFIG__?.prose_writer_api_key_configured,
      ),
      prose_writer_active_provider:
        window.__SCHOLAR_MODEL_CONFIG__?.prose_writer_active_provider ||
        "9router",
      nine_router_base_url:
        window.__SCHOLAR_MODEL_CONFIG__?.nine_router_base_url ||
        "http://localhost:20128/v1",
      nine_router_api_key:
        window.__SCHOLAR_MODEL_CONFIG__?.nine_router_api_key || "9router",
      hermes_prose_model:
        window.__SCHOLAR_MODEL_CONFIG__?.hermes_prose_model ||
        "nousresearch/hermes-3-llama-3.1-70b",
      use_9router_for_prose:
        window.__SCHOLAR_MODEL_CONFIG__?.use_9router_for_prose !== undefined
          ? Boolean(window.__SCHOLAR_MODEL_CONFIG__.use_9router_for_prose)
          : true,
    },
    modelDraft: {
      model_fast:
        window.__SCHOLAR_MODEL_CONFIG__?.model_fast || "gemini-2.5-flash",
      model_smart:
        window.__SCHOLAR_MODEL_CONFIG__?.model_smart || "gemini-2.5-flash",
      model_fallbacks: Array.isArray(
        window.__SCHOLAR_MODEL_CONFIG__?.model_fallbacks,
      )
        ? [...window.__SCHOLAR_MODEL_CONFIG__.model_fallbacks]
        : [],
      model_data_code:
        window.__SCHOLAR_MODEL_CONFIG__?.model_data_code ||
        window.__SCHOLAR_MODEL_CONFIG__?.model_fast ||
        "gemini-2.5-flash",
      model_prose_writer:
        window.__SCHOLAR_MODEL_CONFIG__?.model_prose_writer ||
        window.__SCHOLAR_MODEL_CONFIG__?.model_smart ||
        "gemini-2.5-flash",
      prose_writer_base_url:
        window.__SCHOLAR_MODEL_CONFIG__?.prose_writer_base_url || "",
      prose_writer_api_key: "",
      nine_router_base_url:
        window.__SCHOLAR_MODEL_CONFIG__?.nine_router_base_url ||
        "http://localhost:20128/v1",
      nine_router_api_key:
        window.__SCHOLAR_MODEL_CONFIG__?.nine_router_api_key || "9router",
      hermes_prose_model:
        window.__SCHOLAR_MODEL_CONFIG__?.hermes_prose_model ||
        "nousresearch/hermes-3-llama-3.1-70b",
      use_9router_for_prose:
        window.__SCHOLAR_MODEL_CONFIG__?.use_9router_for_prose !== undefined
          ? Boolean(window.__SCHOLAR_MODEL_CONFIG__.use_9router_for_prose)
          : true,
    },
    fallbackToAdd: "",

    // UI state
    activeTab: "pipeline",
    openDropdown: null,
    showStagePopover: false,
    showOwnerPopover: false,
    ownerAuth: {
      authenticated: false,
      requiresAuth: true,
      connecting: false,
      offline: false,
      backendUrl: "",
      defaultUrl: "",
      urlInput: "",
      passwordInput: "",
      typstAvailable: false,
      supabaseEnabled: false,
      note: "",
      noteType: "info", // info | ok | error
      serverUrlExpanded: false,
    },
    pdfCacheBust: Date.now(),
    isRefreshingPdf: false,
    previewManifest: {
      project_id: "",
      page_count: 0,
      version: "",
      pages: [],
      pdf_url: "",
      compile_ms: 0,
    },
    expandedPreviewViewers: {},

    // Left Sidebar Initial Prompt card state
    isPromptExpanded: false,
    isEditingPrompt: false,
    promptEditBuffer: "",
    isSavingPrompt: false,
    isUpdatingStrictLocal: false,

    // Resizable 3-column split-pane state
    isDesktop: typeof window !== "undefined" ? window.innerWidth >= 1024 : true,
    paneWidths: { ...DEFAULT_PANE_WIDTHS },
    paneCenterRatio: DEFAULT_CENTER_RATIO,
    resizingPane: null, // null | 'left' | 'center'
    _resizeCleanup: null,
    isRunning: false,
    isDraggingFiles: false,
    isUploadingFiles: false,
    isSavingProfile: false,
    isSavingOutline: false,
    isApprovingOutline: false,
    showExportMenu: false,
    showNewProjectModal: false,
    showProfileDrawer: false,
    showRubricEditor: true,
    showProfileAdvanced: false,
    sidebarCollapsed: false,
    logsExpanded: false,
    showRawLogs: false,
    expandedSections: {},
    expandedBibtex: {},
    lightboxAsset: null,
    outlineErrors: [],
    autoScrollLogs: true,
    citationSearch: "",

    // Form inputs
    newProjectForm: {
      title: "",
      topic: "",
      target_word_count: 2500,
      language: "vi",
      custom_instructions: "",
      strict_local_only: false,
    },
    newBannedPhrase: "",
    newPresetName: "",
    newRubricItem: {
      criterion: "",
      weight_percent: 10,
      must_have_evidence: "",
    },
    sectionArgDrafts: {},
    sectionCiteDrafts: {},

    // SSE EventSource state
    eventSource: null,
    sseState: "idle", // idle | connecting | connected | error
    lastEventId: 0,

    // Toast notification
    toast: {
      visible: false,
      type: "info", // info | success | warning | error
      message: "",
      _timer: null,
    },

    // -----------------------------------------------------------------
    // Initialization & Hydration
    // -----------------------------------------------------------------

    async init() {
      this.initSplitPanes();
      window.addEventListener("fineco-preview-expand-state", (evt) => {
        const vid = evt?.detail?.viewerId;
        if (!vid) return;
        this.expandedPreviewViewers = {
          ...this.expandedPreviewViewers,
          [vid]: Boolean(evt.detail.expanded),
        };
      });
      window.addEventListener("fineco-backend-connected", () => {
        this.reloadFromBackend();
      });
      window.addEventListener("fineco-owner-need-auth", () => {
        this.ownerAuth.authenticated = false;
        this.ownerAuth.note = "Sign in to unlock private AI & database.";
        this.ownerAuth.noteType = "error";
        this.showOwnerPopover = true;
        this.$nextTick(() => {
          const inp = document.getElementById("owner-password-input");
          if (inp) inp.focus();
        });
      });
      window.addEventListener("fineco-owner-need-backend", () => {
        this.ownerAuth.authenticated = false;
        this.ownerAuth.note = "Configure a backend server URL to continue.";
        this.ownerAuth.noteType = "error";
        this.ownerAuth.serverUrlExpanded = true;
        this.showOwnerPopover = true;
      });

      const isStaticHost = Boolean(window.__FINECO_STATIC_HOST__);
      if (isStaticHost) {
        this.initOwnerSession();
      } else {
        this.initOwnerSession();
        await this.reloadFromBackend();
      }

      window.addEventListener("beforeunload", () => this.disconnectSSE());
    },

    // -----------------------------------------------------------------
    // Owner Mode Authentication & Backend Server Controls
    // -----------------------------------------------------------------

    normalizeOwnerBackendUrl(raw) {
      const cleaned = String(raw || "").trim().replace(/\/+$/, "");
      if (!cleaned) return "";
      if (!/^https?:\/\//i.test(cleaned)) {
        return `https://${cleaned}`;
      }
      return cleaned;
    },

    get ownerShortHost() {
      const raw = String(this.ownerAuth.backendUrl || "").trim();
      if (!raw) return "";
      try {
        return new URL(raw).host;
      } catch (_) {
        return raw;
      }
    },

    get ownerHeaderTooltip() {
      const url = String(this.ownerAuth.backendUrl || "").trim();
      if (this.ownerAuth.authenticated) {
        return url ? `Owner · ${url}` : "Owner · Signed in";
      }
      if (this.ownerAuth.connecting) {
        return url ? `Connecting · ${url}` : "Connecting to server...";
      }
      return url ? `Owner Mode · ${url}` : "Owner Mode";
    },

    get ownerStatusMeta() {
      const caps = [];
      if (this.ownerAuth.typstAvailable) caps.push("Typst");
      if (this.ownerAuth.supabaseEnabled) caps.push("Supabase");
      if (caps.length > 0) return caps.join(" · ");
      return this.ownerShortHost || "Connected";
    },

    toggleOwnerPopover() {
      this.showStagePopover = false;
      this.openDropdown = null;
      this.showOwnerPopover = !this.showOwnerPopover;
      if (this.showOwnerPopover && !this.ownerAuth.authenticated) {
        this.$nextTick(() => {
          const inp = document.getElementById("owner-password-input");
          if (inp) inp.focus();
        });
      }
    },

    closeOwnerPopover() {
      this.showOwnerPopover = false;
    },

    async ownerFetchWithTimeout(url, options, timeoutMs) {
      const nativeFetch =
        typeof window.__FINECO_NATIVE_FETCH__ === "function"
          ? window.__FINECO_NATIVE_FETCH__
          : window.fetch.bind(window);
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        return await nativeFetch(
          url,
          Object.assign({}, options || {}, { signal: controller.signal }),
        );
      } finally {
        clearTimeout(timer);
      }
    },

    async initOwnerSession() {
      const URL_KEY = "fineco_agent_backend_url_v1";
      const AUTH_KEY = "fineco_agent_owner_key_v1";
      const isStaticHost = Boolean(window.__FINECO_STATIC_HOST__);

      const defaultUrl = this.normalizeOwnerBackendUrl(
        typeof window.__FINECO_GET_DEFAULT_BACKEND_URL__ === "function"
          ? window.__FINECO_GET_DEFAULT_BACKEND_URL__()
          : window.__FINECO_DEFAULT_BACKEND_URL__ ||
              (!isStaticHost ? window.location.origin : ""),
      );
      this.ownerAuth.defaultUrl = defaultUrl;

      let initialUrl = "";
      if (isStaticHost) {
        if (typeof window.__FINECO_GET_API_BASE__ === "function") {
          initialUrl = this.normalizeOwnerBackendUrl(
            window.__FINECO_GET_API_BASE__(),
          );
        }
        if (!initialUrl) {
          try {
            const params = new URLSearchParams(window.location.search);
            initialUrl = this.normalizeOwnerBackendUrl(params.get("backend"));
          } catch (_) {}
        }
        if (!initialUrl) {
          try {
            initialUrl = this.normalizeOwnerBackendUrl(
              window.localStorage.getItem(URL_KEY),
            );
          } catch (_) {}
        }
        if (!initialUrl) initialUrl = defaultUrl;
      } else {
        initialUrl = window.location.origin;
      }

      let savedKey = "";
      if (typeof window.__FINECO_GET_ACCESS_KEY__ === "function") {
        savedKey = String(window.__FINECO_GET_ACCESS_KEY__() || "").trim();
      } else {
        try {
          savedKey = String(window.localStorage.getItem(AUTH_KEY) || "").trim();
        } catch (_) {}
      }

      this.ownerAuth.backendUrl = initialUrl;
      this.ownerAuth.urlInput = initialUrl;

      if (initialUrl) {
        await this.connectOwnerBackend(initialUrl, savedKey, {
          silent: true,
          timeoutMs: isStaticHost ? 65000 : 8000,
        });
      }
    },

    async connectOwnerBackend(
      rawUrl,
      accessKey,
      { silent = false, timeoutMs = 65000 } = {},
    ) {
      const URL_KEY = "fineco_agent_backend_url_v1";
      const AUTH_KEY = "fineco_agent_owner_key_v1";
      const isStaticHost = Boolean(window.__FINECO_STATIC_HOST__);
      const url = this.normalizeOwnerBackendUrl(rawUrl);

      if (!url) {
        this.ownerAuth.authenticated = false;
        this.ownerAuth.connecting = false;
        if (!silent) {
          this.ownerAuth.note = "Enter a valid backend server URL.";
          this.ownerAuth.noteType = "error";
        }
        return false;
      }

      this.ownerAuth.backendUrl = url;
      this.ownerAuth.urlInput = url;
      this.ownerAuth.connecting = true;
      this.ownerAuth.offline = false;
      if (!silent) {
        this.ownerAuth.note = "Connecting to server...";
        this.ownerAuth.noteType = "info";
      }

      try {
        const healthUrl =
          !isStaticHost && url === window.location.origin
            ? "/health"
            : `${url}/health`;
        const healthRes = await this.ownerFetchWithTimeout(
          healthUrl,
          {
            method: "GET",
            mode: healthUrl.startsWith("/") ? "same-origin" : "cors",
            cache: "no-store",
          },
          timeoutMs,
        );
        if (!healthRes.ok) throw new Error(`HTTP ${healthRes.status}`);
        const health = await healthRes.json();

        if (isStaticHost) {
          try {
            window.localStorage.setItem(URL_KEY, url);
          } catch (_) {}
        }

        const requiresAuth = Boolean(health?.auth_required);
        this.ownerAuth.requiresAuth = requiresAuth;
        this.ownerAuth.typstAvailable = Boolean(health?.typst_available);
        this.ownerAuth.supabaseEnabled = Boolean(health?.storage_sync?.enabled);

        if (!requiresAuth) {
          this.ownerAuth.authenticated = true;
          this.ownerAuth.note = "";
          this.ownerAuth.noteType = "info";
          if (typeof window.__FINECO_SET_API_BASE__ === "function") {
            window.__FINECO_SET_API_BASE__(url, {
              accessKey: "",
              modelConfig: health?.model_config || null,
              ready: true,
              notify: true,
            });
          }
          if (!silent) {
            setTimeout(() => {
              this.showOwnerPopover = false;
            }, 350);
          }
          return true;
        }

        const key = String(accessKey || "").trim();
        if (!key) {
          this.ownerAuth.authenticated = false;
          if (!silent) {
            this.ownerAuth.note = "Enter your owner password to sign in.";
            this.ownerAuth.noteType = "error";
          } else {
            this.ownerAuth.note = "";
          }
          if (typeof window.__FINECO_SET_API_BASE__ === "function") {
            window.__FINECO_SET_API_BASE__(url, {
              accessKey: "",
              modelConfig: null,
              ready: false,
              notify: false,
            });
          }
          return false;
        }

        const verifyUrl =
          !isStaticHost && url === window.location.origin
            ? "/api/auth/verify"
            : `${url}/api/auth/verify`;
        const verifyRes = await this.ownerFetchWithTimeout(
          verifyUrl,
          {
            method: "GET",
            mode: verifyUrl.startsWith("/") ? "same-origin" : "cors",
            cache: "no-store",
            headers: { Authorization: `Bearer ${key}` },
          },
          15000,
        );

        if (verifyRes.status === 401) {
          try {
            window.localStorage.removeItem(AUTH_KEY);
          } catch (_) {}
          this.ownerAuth.authenticated = false;
          this.ownerAuth.note = "Incorrect password. Please try again.";
          this.ownerAuth.noteType = "error";
          if (typeof window.__FINECO_SET_API_BASE__ === "function") {
            window.__FINECO_SET_API_BASE__(url, {
              accessKey: "",
              modelConfig: null,
              ready: false,
              notify: false,
            });
          }
          return false;
        }

        if (!verifyRes.ok) throw new Error(`HTTP ${verifyRes.status}`);
        const verified = await verifyRes.json();

        try {
          window.localStorage.setItem(AUTH_KEY, key);
        } catch (_) {}

        this.ownerAuth.passwordInput = "";
        this.ownerAuth.authenticated = true;
        this.ownerAuth.typstAvailable = Boolean(verified?.typst_available);
        this.ownerAuth.supabaseEnabled = Boolean(
          verified?.storage_sync?.enabled,
        );
        this.ownerAuth.note = "";
        this.ownerAuth.noteType = "ok";

        if (typeof window.__FINECO_SET_API_BASE__ === "function") {
          window.__FINECO_SET_API_BASE__(url, {
            accessKey: key,
            modelConfig: verified?.model_config || null,
            ready: true,
            notify: true,
          });
        } else if (!isStaticHost) {
          await this.reloadFromBackend();
        }
        if (!silent) {
          setTimeout(() => {
            this.showOwnerPopover = false;
          }, 300);
        }
        return true;
      } catch (_) {
        this.ownerAuth.authenticated = false;
        this.ownerAuth.offline = true;
        if (!silent) {
          this.ownerAuth.note =
            "Could not reach server. Check URL or wait for startup.";
          this.ownerAuth.noteType = "error";
        }
        return false;
      } finally {
        this.ownerAuth.connecting = false;
      }
    },

    async signInOwner() {
      if (this.ownerAuth.connecting) return;
      const targetUrl =
        this.ownerAuth.backendUrl ||
        this.ownerAuth.urlInput ||
        this.ownerAuth.defaultUrl;
      await this.connectOwnerBackend(targetUrl, this.ownerAuth.passwordInput, {
        silent: false,
        timeoutMs: 65000,
      });
    },

    signOutOwner() {
      const AUTH_KEY = "fineco_agent_owner_key_v1";
      try {
        window.localStorage.removeItem(AUTH_KEY);
      } catch (_) {}

      this.ownerAuth.authenticated = false;
      this.ownerAuth.passwordInput = "";
      this.ownerAuth.note = "Signed out.";
      this.ownerAuth.noteType = "info";

      if (typeof window.__FINECO_SET_API_BASE__ === "function") {
        window.__FINECO_SET_API_BASE__(this.ownerAuth.backendUrl, {
          accessKey: "",
          ready: false,
          notify: false,
        });
      }

      // Reset loaded workspace state when leaving Owner Mode
      this.disconnectSSE();
      this.projects = [];
      this.activeProjectId = "";
      this.activeProject = null;
      this.outline = null;
      this.drafts = [];
      this.bibtexEntries = [];
      this.researchNotes = [];
      this.criticLogs = [];
      this.logs = [];
      this.exports = {
        pdf: false,
        md: false,
        bib: false,
        typ: false,
        tex: false,
        latex_zip: false,
        docx: false,
      };
      this.auditSummary = {
        citations_verified: 0,
        citations_total: 0,
        rubric_match: null,
        style_passed: null,
      };
      this.applyPreviewManifest(
        { page_count: 0, version: "", pages: [], pdf_url: "", compile_ms: 0 },
        "",
      );
      this.$nextTick(() => {
        const inp = document.getElementById("owner-password-input");
        if (inp) inp.focus();
      });
    },

    async saveOwnerServerUrl() {
      const next = this.normalizeOwnerBackendUrl(this.ownerAuth.urlInput);
      if (!next) {
        this.ownerAuth.note = "Enter a valid server URL.";
        this.ownerAuth.noteType = "error";
        return;
      }
      let savedKey = "";
      try {
        savedKey = String(
          window.localStorage.getItem("fineco_agent_owner_key_v1") || "",
        ).trim();
      } catch (_) {}
      const ok = await this.connectOwnerBackend(next, savedKey, {
        silent: false,
        timeoutMs: 65000,
      });
      if (ok) {
        this.showToast("Server URL saved.", "success", 3000);
      }
    },

    async useLocalOwnerServer() {
      this.ownerAuth.urlInput = "http://127.0.0.1:8000";
      let savedKey = "";
      try {
        savedKey = String(
          window.localStorage.getItem("fineco_agent_owner_key_v1") || "",
        ).trim();
      } catch (_) {}
      await this.connectOwnerBackend("http://127.0.0.1:8000", savedKey, {
        silent: false,
        timeoutMs: 4500,
      });
    },

    async resetOwnerServerUrl() {
      try {
        window.localStorage.removeItem("fineco_agent_backend_url_v1");
      } catch (_) {}
      const fallback = this.ownerAuth.defaultUrl || window.location.origin;
      this.ownerAuth.urlInput = fallback;
      let savedKey = "";
      try {
        savedKey = String(
          window.localStorage.getItem("fineco_agent_owner_key_v1") || "",
        ).trim();
      } catch (_) {}
      await this.connectOwnerBackend(fallback, savedKey, {
        silent: false,
        timeoutMs: 65000,
      });
    },

    async reloadFromBackend() {
      if (window.__SCHOLAR_MODEL_CONFIG__ && typeof window.__SCHOLAR_MODEL_CONFIG__ === "object") {
        Object.assign(this.modelConfig, window.__SCHOLAR_MODEL_CONFIG__);
      }

      await Promise.all([
        this.loadApiKeyStatus(true),
        this.loadProjects(),
        this.loadPresets(),
        this.loadBuiltinPresets(),
        this.loadAvailableModels(false),
      ]);

      const savedId = window.localStorage.getItem(
        "scholaragent_active_project",
      );
      const target =
        this.projects.find((p) => p.id === savedId) || this.projects[0] || null;
      if (target) {
        await this.selectProject(target.id);
      } else {
        this.activeProjectId = null;
        this.activeProject = null;
        this.disconnectSSE();
      }
    },

    showToast(message, type = "info", durationMs = 3800) {
      if (this.toast._timer) {
        clearTimeout(this.toast._timer);
      }
      this.toast.message = message;
      this.toast.type = type;
      this.toast.visible = true;
      this.toast._timer = setTimeout(() => {
        this.toast.visible = false;
      }, durationMs);
    },

    async loadProjects() {
      try {
        const res = await fetch("/api/projects");
        if (!res.ok) throw new Error("Failed to load projects");
        this.projects = await res.json();
      } catch (err) {
        console.error(err);
        this.showToast("Unable to load project list.", "error");
      }
    },

    async loadPresets() {
      try {
        const res = await fetch("/api/profiles/presets");
        if (!res.ok) throw new Error("Failed to load profile presets");
        this.presets = await res.json();
      } catch (err) {
        console.error(err);
      }
    },

    async loadBuiltinPresets() {
      try {
        const res = await fetch("/api/profiles/builtin-presets");
        if (!res.ok) throw new Error("Failed to load built-in profile presets");
        this.builtinPresets = await res.json();
      } catch (err) {
        console.error(err);
      }
    },

    async loadApiKeyStatus(autoPrompt = false) {
      try {
        const res = await fetch("/api/settings/status");
        if (!res.ok) return;
        const data = await res.json();
        this.apiKeyStatus = Object.assign(
          {
            configured: false,
            gemini_configured: false,
            gemini_key_count: 0,
            gemini_keys_masked: [],
            openai_compat_configured: false,
            openai_compat_base_url: "",
            openai_compat_model: "",
            openai_compat_api_key_masked: "",
            nine_router_base_url: "http://localhost:20128/v1",
            nine_router_api_key: "9router",
            hermes_prose_model: "nousresearch/hermes-3-llama-3.1-70b",
            use_9router_for_prose: true,
            source: "none",
          },
          data,
        );
        if (data.openai_compat_base_url && !this.apiKeyForm.openai_compat_base_url) {
          this.apiKeyForm.openai_compat_base_url = data.openai_compat_base_url;
        }
        if (data.openai_compat_model && !this.apiKeyForm.openai_compat_model) {
          this.apiKeyForm.openai_compat_model = data.openai_compat_model;
        }
        if (data.nine_router_base_url) {
          this.modelConfig.nine_router_base_url = data.nine_router_base_url;
        }
        if (data.nine_router_api_key) {
          this.modelConfig.nine_router_api_key = data.nine_router_api_key;
        }
        if (data.hermes_prose_model) {
          this.modelConfig.hermes_prose_model = data.hermes_prose_model;
        }
        if (data.use_9router_for_prose !== undefined) {
          this.modelConfig.use_9router_for_prose = Boolean(
            data.use_9router_for_prose,
          );
        }
        if (data.prose_writer_active_provider) {
          this.modelConfig.prose_writer_active_provider =
            data.prose_writer_active_provider;
        }
        if (autoPrompt && !this.apiKeyStatus.configured) {
          this.syncModelDraftFromConfig();
          this.showApiKeyModal = true;
        }
      } catch (err) {
        console.warn("Unable to check API key status:", err);
      }
    },

    async openModelSettingsModal() {
      this.showHeaderModelTooltip = false;
      this.nineRouterSearch = "";
      await this.loadApiKeyStatus(false);
      this.syncModelDraftFromConfig();
      this.apiKeyForm.gemini_api_keys = "";
      this.apiKeyForm.openai_compat_api_key = "";
      this.apiKeyForm.openai_compat_base_url =
        this.apiKeyStatus.openai_compat_base_url || "";
      this.apiKeyForm.openai_compat_model =
        this.apiKeyStatus.openai_compat_model || "";
      this.apiKeyForm.nine_router_base_url =
        this.modelDraft.nine_router_base_url;
      this.apiKeyForm.nine_router_api_key = this.modelDraft.nine_router_api_key;
      this.apiKeyForm.hermes_prose_model = this.modelDraft.hermes_prose_model;
      this.apiKeyForm.use_9router_for_prose =
        this.modelDraft.use_9router_for_prose;
      this.showOpenAiCompatFields = Boolean(
        this.apiKeyStatus.openai_compat_configured ||
          this.modelConfig.prose_writer_active_provider === "openai_compat",
      );
      this.showFallbackModels = false;
      this.showApiKeyModal = true;
      if (this.availableModels.length === 0 && !this.isLoadingModels) {
        this.loadAvailableModels(false);
      }
    },

    async openApiKeyModal() {
      await this.openModelSettingsModal();
    },

    async fetch9RouterModels(source = "popover") {
      if (this.isLoading9RouterModels) return;
      const baseUrl = String(
        source === "modal"
          ? this.apiKeyForm.nine_router_base_url
          : this.modelDraft.nine_router_base_url,
      ).trim();
      const apiKey = String(
        source === "modal"
          ? this.apiKeyForm.nine_router_api_key
          : this.modelDraft.nine_router_api_key,
      ).trim();

      const params = new URLSearchParams();
      if (baseUrl) params.set("base_url", baseUrl);
      if (apiKey) params.set("api_key", apiKey);
      const qs = params.toString();
      const url = qs ? `/api/models/9router?${qs}` : "/api/models/9router";

      this.isLoading9RouterModels = true;
      try {
        const res = await fetch(url);
        if (!res.ok) {
          throw new Error(`HTTP ${res.status}`);
        }
        const data = await res.json();
        this.nineRouterModels = Array.isArray(data.models) ? data.models : [];
        this.nineRouterModelDetails = Array.isArray(data.model_details)
          ? data.model_details
          : [];
        this.nineRouterSearch = "";
        this.nineRouterStatus = {
          checked: true,
          connected: Boolean(data.connected),
          error: data.error || "",
          base_url: data.base_url || baseUrl,
        };
        if (data.connected) {
          this.showToast(
            `Loaded ${this.nineRouterModels.length} model(s) from 9Router.`,
            "success",
            3000,
          );
          if (this.nineRouterModels.length > 0 && this.showApiKeyModal) {
            this.openDropdown = "popover_9router";
          }
        } else {
          this.showToast(
            data.error || "Unable to connect to 9Router.",
            "warning",
            4200,
          );
        }
      } catch (err) {
        console.warn("Unable to fetch 9Router models:", err);
        this.nineRouterModels = [];
        this.nineRouterModelDetails = [];
        this.nineRouterStatus = {
          checked: true,
          connected: false,
          error: err.message || "Unable to connect to 9Router.",
          base_url: baseUrl,
        };
        this.showToast(
          this.nineRouterStatus.error || "Unable to connect to 9Router.",
          "error",
          4200,
        );
      } finally {
        this.isLoading9RouterModels = false;
      }
    },

    async saveUnifiedModelAndKeySettings() {
      if (this.isSavingApiKeys || this.isSavingModels) return;

      const geminiRaw = String(this.apiKeyForm.gemini_api_keys || "").trim();
      const oaUrl = String(this.apiKeyForm.openai_compat_base_url || "").trim();
      const oaKey = String(this.apiKeyForm.openai_compat_api_key || "").trim();
      const oaModel = String(this.apiKeyForm.openai_compat_model || "").trim();

      const modelPayload = {
        model_fast: String(this.modelDraft.model_fast || "").trim(),
        model_smart: String(this.modelDraft.model_smart || "").trim(),
        model_data_code: String(
          this.modelDraft.model_data_code || this.modelDraft.model_fast || "",
        ).trim(),
        model_prose_writer: String(
          this.modelDraft.model_prose_writer || "",
        ).trim(),
        prose_writer_base_url: String(
          this.modelDraft.prose_writer_base_url || "",
        ).trim(),
        nine_router_base_url: String(
          this.modelDraft.nine_router_base_url || "",
        ).trim(),
        nine_router_api_key: String(
          this.modelDraft.nine_router_api_key || "",
        ).trim(),
        hermes_prose_model: String(
          this.modelDraft.hermes_prose_model || "",
        ).trim(),
        use_9router_for_prose: Boolean(this.modelDraft.use_9router_for_prose),
        model_fallbacks: (this.modelDraft.model_fallbacks || [])
          .map((m) => String(m || "").trim())
          .filter(Boolean),
      };
      const proseKey = String(this.modelDraft.prose_writer_api_key || "").trim();
      if (proseKey) {
        modelPayload.prose_writer_api_key = proseKey;
      }
      if (
        !modelPayload.model_fast ||
        !modelPayload.model_smart ||
        !modelPayload.model_data_code
      ) {
        this.showToast(
          "Data/Code, Smart, and Fast models cannot be empty.",
          "warning",
        );
        return;
      }

      this.isSavingApiKeys = true;
      this.isSavingModels = true;
      try {
        // 1. Save API keys / fallback OpenAI-compatible credentials when provided or updated
        const hasKeyUpdates = Boolean(
          geminiRaw ||
            oaKey ||
            oaUrl !== (this.apiKeyStatus.openai_compat_base_url || "") ||
            oaModel !== (this.apiKeyStatus.openai_compat_model || ""),
        );
        if (hasKeyUpdates) {
          const keyPayload = {
            use_9router_for_prose: modelPayload.use_9router_for_prose,
          };
          if (geminiRaw) keyPayload.gemini_api_keys = geminiRaw;
          if (oaUrl) keyPayload.openai_compat_base_url = oaUrl;
          if (oaKey) keyPayload.openai_compat_api_key = oaKey;
          if (oaModel) keyPayload.openai_compat_model = oaModel;
          if (modelPayload.nine_router_base_url) {
            keyPayload.nine_router_base_url = modelPayload.nine_router_base_url;
          }
          if (modelPayload.nine_router_api_key) {
            keyPayload.nine_router_api_key = modelPayload.nine_router_api_key;
          }
          if (modelPayload.hermes_prose_model) {
            keyPayload.hermes_prose_model = modelPayload.hermes_prose_model;
          }

          const keyRes = await fetch("/api/settings/api-keys", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(keyPayload),
          });
          if (!keyRes.ok) {
            const err = await keyRes.json().catch(() => ({}));
            throw new Error(err.detail || "Failed to save API keys.");
          }
          const savedKeys = await keyRes.json();
          this.apiKeyStatus = Object.assign({}, this.apiKeyStatus, savedKeys);
        }

        // 2. Save model routing & 9Router settings
        const modRes = await fetch("/api/settings/models", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(modelPayload),
        });
        if (!modRes.ok) {
          const err = await modRes.json().catch(() => ({}));
          throw new Error(err.detail || "Failed to save model settings.");
        }
        const updated = await modRes.json();
        this.modelConfig = {
          model_fast: updated.model_fast,
          model_smart: updated.model_smart,
          model_fallbacks: Array.isArray(updated.model_fallbacks)
            ? [...updated.model_fallbacks]
            : [],
          model_data_code: updated.model_data_code || updated.model_fast,
          model_prose_writer: updated.model_prose_writer || updated.model_smart,
          prose_writer_base_url: updated.prose_writer_base_url || "",
          prose_writer_api_key_configured: Boolean(
            updated.prose_writer_api_key_configured,
          ),
          prose_writer_active_provider:
            updated.prose_writer_active_provider || "gemini",
          nine_router_base_url:
            updated.nine_router_base_url ||
            this.modelConfig.nine_router_base_url,
          nine_router_api_key:
            updated.nine_router_api_key || this.modelConfig.nine_router_api_key,
          hermes_prose_model:
            updated.hermes_prose_model || this.modelConfig.hermes_prose_model,
          use_9router_for_prose:
            updated.use_9router_for_prose !== undefined
              ? Boolean(updated.use_9router_for_prose)
              : this.modelConfig.use_9router_for_prose,
        };
        this.apiKeyStatus = Object.assign({}, this.apiKeyStatus, {
          nine_router_base_url: this.modelConfig.nine_router_base_url,
          nine_router_api_key: this.modelConfig.nine_router_api_key,
          hermes_prose_model: this.modelConfig.hermes_prose_model,
          use_9router_for_prose: this.modelConfig.use_9router_for_prose,
        });

        this.syncModelDraftFromConfig();
        this.apiKeyForm.gemini_api_keys = "";
        this.apiKeyForm.openai_compat_api_key = "";
        this.showApiKeyModal = false;
        this.showModelPopover = false;

        const routeSummary = this.modelConfig.use_9router_for_prose
          ? `Hermes (${this.modelConfig.hermes_prose_model}) · Gemini (${this.modelConfig.model_data_code})`
          : `Gemini (${this.modelConfig.model_data_code})`;
        this.showToast(`Settings saved: ${routeSummary}.`, "success", 3800);
        if (geminiRaw) {
          this.loadAvailableModels(true);
        }
      } catch (err) {
        console.error(err);
        this.showToast(
          err.message || "Failed to save models and API keys.",
          "error",
          4800,
        );
      } finally {
        this.isSavingApiKeys = false;
        this.isSavingModels = false;
      }
    },

    async saveApiKeySettings() {
      await this.saveUnifiedModelAndKeySettings();
    },

    async selectProject(projectId) {
      if (!projectId) {
        this.disconnectSSE();
        this.activeProjectId = "";
        this.activeProject = null;
        return;
      }
      this.disconnectSSE();
      this.activeProjectId = projectId;
      this.lastEventId = 0;
      this.outlineErrors = [];
      this.expandedSections = {};
      this.editingDraftSectionId = "";
      this.draftEditBuffer = "";
      this.splitEditor.open = false;
      this.splitEditor.activeSectionId = "";
      this.splitEditor.content = "";
      this.splitEditor.buffers = {};
      this.splitEditor.savedBuffers = {};
      this.splitEditor.isDirty = false;
      this.splitEditor.refineResult = null;
      this.splitEditor.showSelectionMenu = false;
      this.showSourceMetaModal = false;
      this.openDropdown = null;
      this.isPromptExpanded = false;
      this.isEditingPrompt = false;
      this.promptEditBuffer = "";
      window.dispatchEvent(new CustomEvent("fineco-preview-collapse-all"));
      this.applyPreviewManifest(
        { page_count: 0, version: "", pages: [], pdf_url: "", compile_ms: 0 },
        projectId,
      );
      window.localStorage.setItem("scholaragent_active_project", projectId);

      await this.hydrateProjectState(projectId);
      this.connectSSE(projectId);
    },

    async hydrateProjectState(projectId = this.activeProjectId) {
      if (!projectId) return;
      try {
        const res = await fetch(`/api/projects/${projectId}/state`);
        if (!res.ok) {
          if (res.status === 404) {
            await this.loadProjects();
            return;
          }
          throw new Error(`State hydration failed (${res.status})`);
        }
        const data = await res.json();
        this.activeProject = data.project;
        this.profile = this.normalizeProfile(data.profile);
        this.newPresetName = this.profile.profile_name || "";
        this.outline = data.outline;
        this.executionPlan = data.execution_plan;
        this.researchNotes = data.research_notes || [];
        this.bibtexEntries = data.bibtex_entries || [];
        this.assetCatalog = data.asset_catalog || {
          project_id: projectId,
          assets: [],
        };
        this.tabularSummaries = data.tabular_summaries || [];
        this.sourceMetadata = data.source_metadata || {};
        this.drafts = data.drafts || [];
        this.criticLogs = data.critic_logs || [];
        this.exports = Object.assign(
          {
            pdf: false,
            md: false,
            bib: false,
            typ: false,
            tex: false,
            latex_zip: false,
            docx: false,
          },
          data.exports || {},
        );
        this.typstAvailable = Boolean(data.typst_available);
        this.typstInstallInstructions = data.typst_install_instructions || "";
        this.isRunning =
          data.running !== undefined
            ? Boolean(data.running)
            : RUNNING_STAGES.has(data.project?.stage || "");
        this.auditSummary = data.audit_summary || {
          citations_verified: 0,
          citations_total: 0,
          rubric_match: null,
          style_passed: null,
        };
        if (data.observability) {
          this.observability = Object.assign(
            {
              total_tokens: 0,
              tokens_in: 0,
              tokens_out: 0,
              cached_tokens: 0,
              cache_hit_ratio_pct: 0,
              tool_calls: 0,
              tool_errors: 0,
              verifier_runs: 0,
              verifier_blocks: 0,
              verifier_self_repairs: 0,
              injection_blocks: 0,
              pending_approvals: 0,
              recent_spans: [],
            },
            data.observability,
          );
        }
        this.pendingApprovals = data.pending_approvals || [];
        this.loadHarnessMemoryAndSkills(projectId);

        // Sync persisted events into console
        const events = data.events || [];
        this.logs = events.map((ev) =>
          this.formatEventLog(ev.event_type, ev.payload, ev.created_at, ev.id),
        );
        if (events.length > 0) {
          this.lastEventId = Math.max(
            this.lastEventId,
            ...events.map((e) => Number(e.id) || 0),
          );
        }

        // Sync project list entry stage/files
        const idx = this.projects.findIndex((p) => p.id === projectId);
        if (idx >= 0) {
          this.projects[idx] = data.project;
        }

        // Sync Typst SVG preview manifest (auto-fetches if compiled artifacts exist without SVGs yet)
        if (data.preview && typeof data.preview === "object") {
          this.applyPreviewManifest(data.preview, projectId);
        } else {
          this.applyPreviewManifest(
            { page_count: 0, version: "", pages: [], pdf_url: "", compile_ms: 0 },
            projectId,
          );
        }
        if (this.exports.pdf || this.exports.typ) {
          this.pdfCacheBust = Date.now();
          if (!(data.preview && Array.isArray(data.preview.pages) && data.preview.pages.length > 0)) {
            this.fetchPreviewManifest(projectId);
          }
        }

        this.$nextTick(() => {
          this.scrollLogsToBottom();
        });
      } catch (err) {
        console.error(err);
        this.showToast("Failed to hydrate workspace state.", "error");
      }
    },

    async loadHarnessMemoryAndSkills(projectId = this.activeProjectId) {
      if (!projectId) return;
      this.isLoadingHarnessPanels = true;
      try {
        const [memRes, skillRes] = await Promise.all([
          fetch(`/api/projects/${projectId}/memory`),
          fetch("/api/skills"),
        ]);
        if (memRes.ok) {
          this.projectMemory = await memRes.json();
        }
        if (skillRes.ok) {
          const sdata = await skillRes.json();
          this.skillsCatalog = sdata.skills || [];
        }
      } catch (err) {
        console.warn("Unable to load memory/skills metadata:", err);
      } finally {
        this.isLoadingHarnessPanels = false;
      }
    },

    async decideApprovalGate(approvalId, decision) {
      if (!this.activeProjectId || !approvalId) return;
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/approvals/${approvalId}`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ decision, note: "Decided via UI Approval Gate" }),
          },
        );
        if (!res.ok) throw new Error(`Approval update failed (${res.status})`);
        this.showToast(
          decision === "approved"
            ? "Approval Gate granted for Level 3 payload."
            : "Approval Gate rejected.",
          decision === "approved" ? "success" : "warning",
        );
        await this.hydrateProjectState(this.activeProjectId);
      } catch (err) {
        console.error(err);
        this.showToast("Failed to submit approval decision.", "error");
      }
    },

    async approveLearnedSkill(slug) {
      if (!slug) return;
      try {
        const res = await fetch(`/api/skills/learned/${encodeURIComponent(slug)}/approve`, {
          method: "POST",
        });
        if (!res.ok) throw new Error(`Skill approval failed (${res.status})`);
        this.showToast(`Activated learned skill '${slug}'.`, "success");
        await this.loadHarnessMemoryAndSkills(this.activeProjectId);
      } catch (err) {
        console.error(err);
        this.showToast("Failed to approve learned skill.", "error");
      }
    },

    normalizeProfile(raw) {
      const base = defaultProfileObject();
      const merged = Object.assign({}, base, raw || {});
      merged.domain_mode = [
        "economics_business",
        "stem_math",
        "general_academic",
      ].includes(raw?.domain_mode)
        ? raw.domain_mode
        : "economics_business";
      merged.enforce_academic_markdown_skill =
        raw?.enforce_academic_markdown_skill !== undefined
          ? Boolean(raw.enforce_academic_markdown_skill)
          : true;
      merged.voice_sample =
        typeof raw?.voice_sample === "string" ? raw.voice_sample : "";
      merged.source_priority = Object.assign(
        {},
        base.source_priority,
        raw?.source_priority || {},
      );
      merged.structural_preferences = Object.assign(
        {},
        base.structural_preferences,
        raw?.structural_preferences || {},
      );
      merged.banned_phrases = Array.isArray(raw?.banned_phrases)
        ? [...raw.banned_phrases]
        : [...base.banned_phrases];
      merged.rubric_criteria = Array.isArray(raw?.rubric_criteria)
        ? raw.rubric_criteria.map((r) => ({ ...r }))
        : base.rubric_criteria.map((r) => ({ ...r }));
      return merged;
    },

    // -----------------------------------------------------------------
    // EventSource SSE Real-Time Connection
    // -----------------------------------------------------------------

    disconnectSSE() {
      if (this.eventSource) {
        this.eventSource.close();
        this.eventSource = null;
      }
      this.sseState = "idle";
    },

    connectSSE(projectId) {
      this.disconnectSSE();
      if (!projectId || typeof EventSource === "undefined") return;

      this.sseState = "connecting";
      const url = `/api/projects/${projectId}/events?after_id=${this.lastEventId}`;
      const es = new EventSource(url);
      this.eventSource = es;

      es.onopen = () => {
        this.sseState = "connected";
      };

      es.onerror = () => {
        if (this.eventSource === es) {
          this.sseState =
            es.readyState === EventSource.CLOSED ? "error" : "connecting";
        }
      };

      const eventTypes = [
        "stage_started",
        "log_message",
        "section_updated",
        "critic_result",
        "awaiting_approval",
        "pdf_compiled",
        "error",
      ];

      for (const evtName of eventTypes) {
        es.addEventListener(evtName, (evt) => {
          if (this.activeProjectId !== projectId) return;
          try {
            const payload = JSON.parse(evt.data);
            const evId = Number(payload.id || evt.lastEventId || 0);
            if (evId > 0) {
              if (evId <= this.lastEventId) return;
              this.lastEventId = evId;
            }
            this.handleSSEEvent(evtName, payload);
          } catch (parseErr) {
            console.warn("Malformed SSE event payload:", parseErr);
          }
        });
      }
    },

    handleSSEEvent(eventType, payload) {
      this.logs.push(
        this.formatEventLog(eventType, payload, payload.timestamp, payload.id),
      );
      if (this.logs.length > 400) {
        this.logs = this.logs.slice(-400);
      }
      this.$nextTick(() => this.scrollLogsToBottom());

      if (eventType === "stage_started") {
        const nextStage = payload.stage;
        if (this.activeProject && nextStage) {
          this.activeProject.stage = nextStage;
          this.activeProject.failed_stage = null;
          this.isRunning = RUNNING_STAGES.has(nextStage);
          const pIdx = this.projects.findIndex(
            (p) => p.id === this.activeProject.id,
          );
          if (pIdx >= 0) {
            this.projects[pIdx].stage = nextStage;
            this.projects[pIdx].failed_stage = null;
          }
        }
        if (
          nextStage === "RESEARCH" ||
          nextStage === "AWAITING_OUTLINE_APPROVAL" ||
          nextStage === "EXPORTED"
        ) {
          this.hydrateProjectState(this.activeProjectId);
        }
        return;
      }

      if (eventType === "awaiting_approval") {
        if (this.activeProject) {
          this.activeProject.stage = "AWAITING_OUTLINE_APPROVAL";
        }
        this.isRunning = false;
        this.activeTab = "outline";
        this.showToast(
          "Stage 4 Outline ready! Review sections and click Approve & Start Drafting.",
          "success",
          5500,
        );
        this.hydrateProjectState(this.activeProjectId);
        return;
      }

      if (eventType === "section_updated") {
        this.upsertDraftFromSSE(payload);
        return;
      }

      if (eventType === "critic_result") {
        this.criticLogs.push(payload);
        this.recomputeAuditSummaryFromCritic();
        return;
      }

      if (eventType === "pdf_compiled") {
        this.exports.md =
          Boolean(payload.final_essay_md_path) || this.exports.md;
        this.exports.typ =
          Boolean(payload.final_essay_typ_path) || this.exports.typ;
        this.exports.pdf = Boolean(payload.pdf_compiled);
        this.pdfCacheBust = Date.now();
        if (this.exports.pdf) {
          this.showToast(
            "PDF compiled. Ready to preview or export to Word (.docx) and LaTeX.",
            "success",
            4500,
          );
        } else {
          this.showToast(
            "Essay assembled. Ready to export to Word (.docx), PDF, or LaTeX.",
            "success",
            4800,
          );
        }
        this.hydrateProjectState(this.activeProjectId);
        return;
      }

      if (eventType === "error") {
        if (this.activeProject) {
          this.activeProject.stage = "FAILED";
          if (payload.failed_stage) {
            this.activeProject.failed_stage = payload.failed_stage;
          }
          const pIdx = this.projects.findIndex(
            (p) => p.id === this.activeProject.id,
          );
          if (pIdx >= 0) {
            this.projects[pIdx].stage = "FAILED";
            if (payload.failed_stage) {
              this.projects[pIdx].failed_stage = payload.failed_stage;
            }
          }
        }
        this.isRunning = false;
        this.showToast(
          payload.message || "Pipeline encountered an error.",
          "error",
          6000,
        );
      }
    },

    upsertDraftFromSSE(payload) {
      const secId = payload.section_id;
      if (!secId) return;
      const existing = this.drafts.find((d) => d.section_id === secId);
      if (existing) {
        if (payload.title) existing.title = payload.title;
        if (payload.status) existing.status = payload.status;
        if (payload.iteration !== undefined)
          existing.iteration = payload.iteration;
        if (payload.word_count !== undefined)
          existing.word_count = payload.word_count;
        if (payload.rubric_score !== undefined)
          existing.rubric_score = payload.rubric_score;
        if (Array.isArray(payload.cite_keys_used)) {
          existing.cite_keys_used = payload.cite_keys_used;
        }
        if (Array.isArray(payload.figures_used)) {
          existing.figures_used = payload.figures_used;
        }
        if (payload.status === "approved" || payload.status === "failed") {
          this.hydrateProjectState(this.activeProjectId);
        }
      } else {
        this.drafts.push({
          section_id: secId,
          title: payload.title || secId,
          target_words: 0,
          content_md: "",
          word_count: payload.word_count || 0,
          cite_keys_used: payload.cite_keys_used || [],
          figures_used: payload.figures_used || [],
          iteration: payload.iteration || 1,
          rubric_score: payload.rubric_score ?? null,
          deterministic_passed: payload.deterministic_passed ?? null,
          style_passed: null,
          status: payload.status || "drafting",
        });
      }
    },

    recomputeAuditSummaryFromCritic() {
      if (!this.criticLogs.length) return;
      const latestBySec = {};
      for (const rep of this.criticLogs) {
        const prev = latestBySec[rep.section_id];
        if (!prev || rep.iteration >= prev.iteration) {
          latestBySec[rep.section_id] = rep;
        }
      }
      const list = Object.values(latestBySec);
      const avg = Math.round(
        list.reduce((acc, r) => acc + (Number(r.rubric_score) || 0), 0) /
          list.length,
      );
      this.auditSummary.rubric_match = avg;
      this.auditSummary.style_passed = list.every(
        (r) => Boolean(r.deterministic_passed) && Boolean(r.style_passed),
      );
    },

    formatSectionLabel(sectionId) {
      const raw = String(sectionId || "").trim();
      if (!raw) return "section";
      const match = raw.match(/(\d+)/);
      if (match) {
        return `section ${parseInt(match[1], 10)}`;
      }
      const sec = (this.drafts || []).find((d) => d.section_id === raw);
      if (sec?.title) return sec.title;
      return raw;
    },

    isNoisyLogMessage(rawMsg, eventType, payload) {
      if (eventType === "error" || eventType === "awaiting_approval" || eventType === "pdf_compiled") {
        return false;
      }
      if (eventType === "critic_result" || eventType === "stage_started") {
        return false;
      }
      if (eventType === "section_updated") {
        const st = String(payload?.status || "").toLowerCase();
        // Avoid duplicating noisy intermediate revising/updated ticks when critic_result already logs scores
        return st !== "approved" && st !== "failed" && st !== "drafting";
      }
      const text = String(rawMsg || "").trim();
      if (!text) return true;
      if (
        /(stage\s*[1-6]\s*·|paused at\s+stage|progress saved|failing over|falling back|cross-provider failover|9router fallback)/i.test(
          text,
        )
      ) {
        return false;
      }
      const noisyPattern =
        /(traceback|stack\s*trace|deterministic=|issues=\d+|tokens_in|tokens_out|cached_tokens|cache_hit|prompt_cache|sha-?256|\[debug\]|\[trace\]|\[retry\]|backoff|retrying|attempt\s+\d+\/\d+|http\s+[45]\d\d|rate\s*limit|sleeping\s+\d|tool_call|agentloop|checkpoint\s+saved|json\s+schema|parsed\s+\d+\s+tokens|^\s*\{.*\}\s*$)/i;
      return noisyPattern.test(text);
    },

    summarizeActivityMessage(eventType, payload, rawMsg) {
      if (eventType === "stage_started") {
        const stage = String(payload?.stage || "").toUpperCase();
        const stageLabels = {
          INPUT: "Stage 1 · Workspace initialized",
          INGESTING: "Stage 1 · Indexing uploaded sources",
          PLANNING: "Stage 2 · Planning research and quantitative analysis",
          RESEARCH: "Stage 3 · Verifying academic references",
          AWAITING_OUTLINE_APPROVAL: "Stage 4 · Outline ready, awaiting approval",
          DRAFTING: "Stage 5 · Drafting essay sections",
          EXPORTING: "Stage 6 · Compiling and exporting essay",
          EXPORTED: "Stage 6 · Essay compiled and exported",
        };
        return stageLabels[stage] || "Moving to next pipeline stage";
      }
      if (eventType === "section_updated") {
        const secLabel = this.formatSectionLabel(payload?.section_id);
        const st = String(payload?.status || "").toLowerCase();
        const score = payload?.rubric_score;
        if (st === "approved") {
          return score !== undefined && score !== null
            ? `Approved ${secLabel} (${score}/100)`
            : `Approved ${secLabel}`;
        }
        if (st === "drafting") {
          return `Drafting ${secLabel}`;
        }
        if (st === "revising") {
          return `Revising ${secLabel} (iteration ${payload?.iteration || 1})`;
        }
        if (st === "failed") {
          return `Audit threshold not met for ${secLabel}`;
        }
        return `Updated ${secLabel}`;
      }
      if (eventType === "critic_result") {
        const secLabel = this.formatSectionLabel(payload?.section_id);
        const score = payload?.rubric_score;
        const passed = Boolean(payload?.deterministic_passed) && Number(score) >= 85;
        if (score !== undefined && score !== null) {
          return passed
            ? `Audited ${secLabel} (${score}/100)`
            : `Audited ${secLabel}: ${score}/100, revision required`;
        }
        return `Audited ${secLabel}`;
      }
      if (eventType === "awaiting_approval") {
        const count = Number(payload?.section_count) || 0;
        return count > 0
          ? `Outline generated (${count} sections), awaiting approval`
          : "Outline generated, awaiting approval";
      }
      if (eventType === "pdf_compiled") {
        return payload?.pdf_compiled
          ? "Compiled and exported PDF"
          : "Assembled and exported Markdown";
      }
      if (eventType === "error") {
        const firstLine = String(rawMsg || "Pipeline error occurred")
          .split(/\r?\n/)[0]
          .replace(/^(error|exception|pipelineerror)\s*:\s*/i, "")
          .trim();
        const clipped =
          firstLine.length > 110 ? `${firstLine.slice(0, 107)}...` : firstLine;
        return clipped.toLowerCase().startsWith("error")
          ? clipped
          : `Error: ${clipped}`;
      }
      const cleaned = this.formatLogText(
        String(rawMsg || "")
          .split(/\r?\n/)[0]
          .replace(/^\[[^\]]+\]\s*/, "")
          .trim(),
      );
      if (!cleaned) return "";
      return cleaned.length > 120 ? `${cleaned.slice(0, 117)}...` : cleaned;
    },

    formatEventLog(eventType, payload, timestamp, id) {
      const ts = timestamp ? new Date(timestamp) : new Date();
      const validTs = !Number.isNaN(ts.getTime());
      const timeStr = validTs
        ? ts.toLocaleTimeString([], { hour12: false })
        : "";
      const shortTime = validTs
        ? ts.toLocaleTimeString([], {
            hour: "2-digit",
            minute: "2-digit",
            hour12: false,
          })
        : "--:--";

      let level = payload?.level || "info";
      let msg = payload?.message || "";
      if (eventType === "stage_started") {
        if (String(payload?.stage || "").toUpperCase() === "EXPORTED") {
          level = "success";
        }
        msg = msg || `Entered stage ${payload?.stage || ""}`;
      } else if (eventType === "section_updated") {
        if (payload?.status === "approved") level = "success";
        else if (payload?.status === "failed") level = "error";
        else if (payload?.status === "revising") level = "warning";
        msg = `Section ${payload?.section_id}: ${payload?.status || "updated"} (iter ${payload?.iteration || 1}${payload?.rubric_score !== undefined ? `, rubric ${payload.rubric_score}%` : ""})`;
      } else if (eventType === "critic_result") {
        level =
          payload?.deterministic_passed && payload?.rubric_score >= 85
            ? "success"
            : "warning";
        msg = `Critic [${payload?.section_id} #${payload?.iteration}]: score=${payload?.rubric_score}/100, deterministic=${payload?.deterministic_passed ? "PASS" : "FAIL"}, issues=${(payload?.issues || []).length}`;
      } else if (eventType === "awaiting_approval") {
        level = "warning";
        msg = `HITL Gate paused: outline "${payload?.title || ""}" (${payload?.section_count || 0} sections) awaiting approval.`;
      } else if (eventType === "pdf_compiled") {
        level = payload?.pdf_compiled ? "success" : "warning";
        msg = payload?.pdf_compiled
          ? "Stage 6 Typst PDF compiled successfully."
          : "Stage 6 exported Markdown/Typst (PDF not compiled).";
      } else if (eventType === "error") {
        level = "error";
        msg = payload?.message || "Pipeline error.";
      }

      const isVerbose = this.isNoisyLogMessage(msg, eventType, payload);
      const summary = this.summarizeActivityMessage(eventType, payload, msg);

      return {
        uid: `${id || 0}-${Math.random().toString(36).slice(2, 7)}`,
        time: timeStr,
        shortTime,
        eventType,
        stage: payload?.failed_stage || payload?.stage || "",
        level,
        message: msg,
        summary,
        isVerbose,
      };
    },

    get activityLogs() {
      const result = [];
      for (const entry of this.logs) {
        if (entry.isVerbose || !entry.summary) continue;
        const prev = result[result.length - 1];
        if (prev && prev.summary === entry.summary && prev.shortTime === entry.shortTime) {
          continue;
        }
        result.push(entry);
      }
      return result;
    },

    get visibleLogs() {
      return this.showRawLogs ? this.logs : this.activityLogs;
    },

    get latestLog() {
      if (this.showRawLogs) {
        return this.logs.length > 0 ? this.logs[this.logs.length - 1] : null;
      }
      const clean = this.activityLogs;
      if (clean.length > 0) return clean[clean.length - 1];
      return this.logs.length > 0 ? this.logs[this.logs.length - 1] : null;
    },

    formatLogText(text) {
      if (!text) return "";
      return String(text).replace(/https?:\/\/[^\s)]+/g, (url) => {
        if (url.length <= 44) return url;
        try {
          const parsed = new URL(url);
          const tail = parsed.pathname.split("/").filter(Boolean).pop() || "";
          const shortTail = tail.length > 16 ? `…${tail.slice(-12)}` : tail;
          return `${parsed.host}/…/${shortTail}`;
        } catch {
          return `${url.slice(0, 28)}…${url.slice(-10)}`;
        }
      });
    },

    toggleLogsDrawer() {
      this.logsExpanded = !this.logsExpanded;
      if (this.logsExpanded) {
        this.$nextTick(() => this.scrollLogsToBottom());
      }
    },

    scrollLogsToBottom() {
      if (!this.autoScrollLogs) return;
      const el = document.getElementById("sse-log-console");
      if (el) {
        el.scrollTop = el.scrollHeight;
      }
    },

    // -----------------------------------------------------------------
    // Project Actions
    // -----------------------------------------------------------------

    async createProject() {
      const title = this.newProjectForm.title.trim();
      const topic = this.newProjectForm.topic.trim();
      if (!title || !topic) {
        this.showToast(
          "Please enter both a project title and essay topic.",
          "warning",
        );
        return;
      }

      try {
        const res = await fetch("/api/projects", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title,
            topic,
            initial_prompt: topic,
            target_word_count:
              Number(this.newProjectForm.target_word_count) || 2500,
            language: this.newProjectForm.language || "vi",
            custom_instructions: this.newProjectForm.custom_instructions.trim(),
            strict_local_only: Boolean(this.newProjectForm.strict_local_only),
          }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Failed to create project");
        }
        const created = await res.json();
        this.showNewProjectModal = false;
        this.newProjectForm = {
          title: "",
          topic: "",
          target_word_count: 2500,
          language: "vi",
          custom_instructions: "",
          strict_local_only: false,
        };
        await this.loadProjects();
        await this.selectProject(created.id);
        this.showToast(`Created project "${created.title}".`, "success");
      } catch (err) {
        this.showToast(err.message || "Error creating project.", "error");
      }
    },

    async deleteCurrentProject() {
      if (!this.activeProject) return;
      const confirmed = window.confirm(
        `Delete project "${this.activeProject.title}" and its workspace files?`,
      );
      if (!confirmed) return;

      const deletedId = this.activeProject.id;
      try {
        const res = await fetch(`/api/projects/${deletedId}`, {
          method: "DELETE",
        });
        if (!res.ok) throw new Error("Delete failed");
        this.disconnectSSE();
        await this.loadProjects();
        const next = this.projects[0] || null;
        if (next) {
          await this.selectProject(next.id);
        } else {
          this.activeProjectId = "";
          this.activeProject = null;
          window.localStorage.removeItem("scholaragent_active_project");
        }
        this.showToast("Project deleted.", "info");
      } catch (err) {
        this.showToast("Failed to delete project.", "error");
      }
    },

    // -----------------------------------------------------------------
    // Local Source File Upload & Deletion
    // -----------------------------------------------------------------

    async handleFileDrop(event) {
      this.isDraggingFiles = false;
      const fileList = event.dataTransfer?.files;
      if (fileList && fileList.length > 0) {
        await this.uploadFiles(fileList);
      }
    },

    async handleFileSelect(event) {
      const fileList = event.target?.files;
      if (fileList && fileList.length > 0) {
        await this.uploadFiles(fileList);
      }
      if (event.target) event.target.value = "";
    },

    async uploadFiles(fileList) {
      if (!this.activeProjectId) {
        this.showToast("Create or select a project first.", "warning");
        return;
      }
      const formData = new FormData();
      for (const file of fileList) {
        formData.append("files", file);
      }

      this.isUploadingFiles = true;
      try {
        const res = await fetch(`/api/projects/${this.activeProjectId}/files`, {
          method: "POST",
          body: formData,
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Upload failed");
        }
        const uploaded = await res.json();
        await this.hydrateProjectState(this.activeProjectId);
        this.showToast(
          `Uploaded ${uploaded.length} source file(s).`,
          "success",
        );
      } catch (err) {
        this.showToast(err.message || "File upload failed.", "error");
      } finally {
        this.isUploadingFiles = false;
      }
    },

    async deleteFile(filename) {
      if (!this.activeProjectId || !filename) return;
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/files/${encodeURIComponent(filename)}`,
          { method: "DELETE" },
        );
        if (!res.ok) throw new Error("Could not delete file");
        await this.hydrateProjectState(this.activeProjectId);
        this.showToast(`Removed ${filename}.`, "info");
      } catch (err) {
        this.showToast(err.message || "Failed to remove file.", "error");
      }
    },

    // -----------------------------------------------------------------
    // Professor Profile & Presets
    // -----------------------------------------------------------------

    get toneShortLabel() {
      const map = {
        formal_academic: "Formal",
        analytical_critical: "Analytical",
        practical_applied: "Applied",
      };
      return map[this.profile?.tone] || "Formal";
    },

    get domainModeShortLabel() {
      const map = {
        economics_business: "Economics & Finance",
        stem_math: "STEM & Math",
        general_academic: "General Academic",
      };
      return map[this.profile?.domain_mode] || "Economics & Finance";
    },

    get activeSkillFileLabel() {
      const mode = this.profile?.domain_mode || "economics_business";
      if (mode === "economics_business") return "economics_skill.md";
      if (mode === "stem_math") return "authoring_skill.md";
      return "general_academic";
    },

    addBannedPhrase() {
      const phrase = this.newBannedPhrase.trim();
      if (!phrase) return;
      if (!this.profile.banned_phrases.includes(phrase)) {
        this.profile.banned_phrases.push(phrase);
      }
      this.newBannedPhrase = "";
    },

    removeBannedPhrase(index) {
      this.profile.banned_phrases.splice(index, 1);
    },

    addRubricCriterion() {
      const criterion = this.newRubricItem.criterion.trim();
      const evidence = this.newRubricItem.must_have_evidence.trim();
      if (!criterion || !evidence) {
        this.showToast(
          "Enter both criterion name and required evidence.",
          "warning",
        );
        return;
      }
      this.profile.rubric_criteria.push({
        criterion,
        weight_percent: Math.max(
          0,
          Math.min(100, Number(this.newRubricItem.weight_percent) || 10),
        ),
        must_have_evidence: evidence,
      });
      this.newRubricItem = {
        criterion: "",
        weight_percent: 10,
        must_have_evidence: "",
      };
    },

    removeRubricCriterion(index) {
      this.profile.rubric_criteria.splice(index, 1);
    },

    get totalRubricWeight() {
      return (this.profile.rubric_criteria || []).reduce(
        (sum, item) => sum + (Number(item.weight_percent) || 0),
        0,
      );
    },

    async loadAuthoringSkillForDomain(force = false) {
      const domainMode = this.profile?.domain_mode || "economics_business";
      if (
        !force &&
        this.authoringSkillContent &&
        this.authoringSkillLoadedDomain === domainMode
      ) {
        return;
      }
      this.isLoadingAuthoringSkill = true;
      try {
        const res = await fetch(
          `/api/templates/authoring-skill?domain_mode=${encodeURIComponent(domainMode)}`,
        );
        if (res.ok) {
          const data = await res.json();
          this.authoringSkillContent =
            data.content || `(Skill template for ${domainMode} is empty)`;
          this.authoringSkillLoadedDomain = domainMode;
        } else {
          this.authoringSkillContent = `(Failed to load skill template for ${domainMode})`;
        }
      } catch (_err) {
        this.authoringSkillContent = `(Failed to load skill template for ${domainMode})`;
      } finally {
        this.isLoadingAuthoringSkill = false;
      }
    },

    async toggleAuthoringSkillPreview() {
      this.showAuthoringSkillPreview = !this.showAuthoringSkillPreview;
      if (this.showAuthoringSkillPreview) {
        await this.loadAuthoringSkillForDomain(false);
      }
    },

    async saveProfile() {
      if (!this.activeProjectId) return false;
      this.isSavingProfile = true;
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/profile`,
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(this.profile),
          },
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Invalid Professor Profile");
        }
        this.profile = this.normalizeProfile(await res.json());
        this.showToast("Professor Profile saved.", "success");
        return true;
      } catch (err) {
        this.showToast(err.message || "Failed to save profile.", "error");
        return false;
      } finally {
        this.isSavingProfile = false;
      }
    },

    async saveProfileAsPreset() {
      const name = (
        this.newPresetName ||
        this.profile.profile_name ||
        ""
      ).trim();
      if (!name) {
        this.showToast("Provide a profile name to save as preset.", "warning");
        return;
      }
      this.profile.profile_name = name;
      try {
        const res = await fetch("/api/profiles/presets", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(this.profile),
        });
        if (!res.ok) throw new Error("Failed to save preset");
        const saved = await res.json();
        await this.loadPresets();
        this.selectedPresetId = saved.id;
        if (this.activeProjectId) {
          await this.saveProfile();
        }
        this.showToast(`Saved preset "${saved.profile_name}".`, "success");
      } catch (err) {
        this.showToast(err.message || "Unable to save preset.", "error");
      }
    },

    async applyBuiltinPreset(preset) {
      if (!preset) return;
      this.selectedPresetId = preset.id || "";
      this.profile = this.normalizeProfile(preset.profile);
      this.newPresetName = preset.profile_name;
      if (this.showAuthoringSkillPreview) {
        this.loadAuthoringSkillForDomain(true);
      }
      if (this.activeProjectId) {
        await this.saveProfile();
      }
      this.showToast(`Applied preset "${preset.profile_name}".`, "success");
    },

    async applySelectedPreset() {
      const preset =
        this.builtinPresets.find((p) => p.id === this.selectedPresetId) ||
        this.presets.find((p) => p.id === this.selectedPresetId);
      if (!preset) return;
      this.profile = this.normalizeProfile(preset.profile);
      this.newPresetName = preset.profile_name;
      if (this.showAuthoringSkillPreview) {
        this.loadAuthoringSkillForDomain(true);
      }
      if (this.activeProjectId) {
        await this.saveProfile();
      }
      this.showToast(`Loaded preset "${preset.profile_name}".`, "info");
    },

    // -----------------------------------------------------------------
    // Pipeline Execution & Stage 4 HITL Outline Editor
    // -----------------------------------------------------------------

    async runPipeline(forceRestart = false) {
      if (!this.activeProjectId) {
        this.showToast("Select or create a project first.", "warning");
        return;
      }
      this.outlineErrors = [];
      try {
        await this.saveProfile();
        const res = await fetch(`/api/projects/${this.activeProjectId}/run`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ force_restart: forceRestart }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          if (this.sseState !== "connected") {
            await this.hydrateProjectState(this.activeProjectId);
          }
          throw new Error(err.detail || "Failed to start pipeline");
        }
        const data = await res.json().catch(() => ({}));
        this.isRunning = true;
        if (this.activeProject) {
          this.activeProject.failed_stage = null;
          if (data.stage) this.activeProject.stage = data.stage;
        }
        this.activeTab = "pipeline";
        if (this.sseState !== "connected") {
          this.connectSSE(this.activeProjectId);
        }
        this.showToast(
          data.status === "resumed"
            ? `Resuming pipeline from ${data.resumed_from || "checkpoint"}...`
            : "Pipeline started (Stages 1–4 up to Outline Gate).",
          "info",
        );
      } catch (err) {
        this.showToast(err.message || "Could not start pipeline.", "error");
      }
    },

    async resumePipeline() {
      if (!this.activeProjectId) {
        this.showToast("Select or create a project first.", "warning");
        return;
      }
      this.outlineErrors = [];
      try {
        await this.saveProfile();
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/resume`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ force_restart: false }),
          },
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          if (this.sseState !== "connected") {
            await this.hydrateProjectState(this.activeProjectId);
          }
          throw new Error(err.detail || "Failed to resume pipeline");
        }
        const data = await res.json().catch(() => ({}));
        this.isRunning = true;
        if (this.activeProject) {
          this.activeProject.failed_stage = null;
          if (data.stage) this.activeProject.stage = data.stage;
        }
        this.activeTab = "pipeline";
        if (this.sseState !== "connected") {
          this.connectSSE(this.activeProjectId);
        }
        this.showToast(
          `Resuming pipeline from ${data.resumed_from || "last checkpoint"} (reusing completed drafts).`,
          "info",
          4500,
        );
      } catch (err) {
        this.showToast(err.message || "Could not resume pipeline.", "error");
      }
    },

    addOutlineSection() {
      if (!this.outline) {
        this.outline = {
          title: this.activeProject?.title || "Untitled Academic Essay",
          sections: [],
        };
      }
      const nextNum = this.outline.sections.length + 1;
      const nextId = `sec_${String(nextNum).padStart(2, "0")}`;
      this.outline.sections.push({
        id: nextId,
        title: `New Section ${nextNum}`,
        target_words: 450,
        key_arguments: ["Core argument supported by evidence"],
        sub_points: [],
        assigned_cite_keys: [],
        assigned_figures: [],
        assigned_tables: [],
        rubric_criteria: [],
        rubric_mapping: [],
      });
    },

    removeOutlineSection(index) {
      if (!this.outline) return;
      this.outline.sections.splice(index, 1);
    },

    moveOutlineSection(index, direction) {
      if (!this.outline) return;
      const target = index + direction;
      if (target < 0 || target >= this.outline.sections.length) return;
      const sections = [...this.outline.sections];
      const [moved] = sections.splice(index, 1);
      sections.splice(target, 0, moved);
      this.outline.sections = sections;
    },

    addSectionArgument(secIdx) {
      const text = (this.sectionArgDrafts[secIdx] || "").trim();
      if (!text || !this.outline?.sections[secIdx]) return;
      this.outline.sections[secIdx].key_arguments.push(text);
      this.sectionArgDrafts[secIdx] = "";
    },

    removeSectionArgument(secIdx, argIdx) {
      this.outline?.sections[secIdx]?.key_arguments.splice(argIdx, 1);
    },

    addSectionCiteKey(secIdx) {
      const raw = (this.sectionCiteDrafts[secIdx] || "")
        .trim()
        .replace(/^@/, "");
      if (!raw || !this.outline?.sections[secIdx]) return;
      const list = this.outline.sections[secIdx].assigned_cite_keys;
      if (!list.includes(raw)) {
        list.push(raw);
      }
      this.sectionCiteDrafts[secIdx] = "";
    },

    toggleSectionCiteKey(secIdx, key) {
      const sec = this.outline?.sections[secIdx];
      if (!sec) return;
      const i = sec.assigned_cite_keys.indexOf(key);
      if (i >= 0) sec.assigned_cite_keys.splice(i, 1);
      else sec.assigned_cite_keys.push(key);
    },

    toggleSectionFigure(secIdx, figPath) {
      const sec = this.outline?.sections[secIdx];
      if (!sec) return;
      const i = sec.assigned_figures.indexOf(figPath);
      if (i >= 0) sec.assigned_figures.splice(i, 1);
      else sec.assigned_figures.push(figPath);
    },

    toggleSectionRubric(secIdx, criterion) {
      const sec = this.outline?.sections[secIdx];
      if (!sec) return;
      if (!Array.isArray(sec.rubric_mapping)) sec.rubric_mapping = [];
      const i = sec.rubric_mapping.indexOf(criterion);
      if (i >= 0) sec.rubric_mapping.splice(i, 1);
      else sec.rubric_mapping.push(criterion);
      sec.rubric_criteria = [...sec.rubric_mapping];
    },

    get outlineTotalWords() {
      if (!this.outline?.sections) return 0;
      return this.outline.sections.reduce(
        (sum, sec) => sum + (Number(sec.target_words) || 0),
        0,
      );
    },

    async saveOutline() {
      if (!this.activeProjectId || !this.outline) return false;
      this.isSavingOutline = true;
      this.outlineErrors = [];
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/outline`,
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(this.outline),
          },
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          if (err.detail?.errors) {
            this.outlineErrors = err.detail.errors;
          } else {
            this.outlineErrors = [err.detail || "Outline validation failed."];
          }
          this.showToast(
            "Outline validation failed. Fix highlighted issues.",
            "error",
          );
          return false;
        }
        this.outline = await res.json();
        this.showToast("Outline saved and validated.", "success");
        return true;
      } catch (err) {
        this.showToast(err.message || "Failed to save outline.", "error");
        return false;
      } finally {
        this.isSavingOutline = false;
      }
    },

    async approveOutline() {
      if (!this.activeProjectId || !this.outline) return;
      this.isApprovingOutline = true;
      this.outlineErrors = [];
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/approve-outline`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              outline: this.outline,
              force_redraft: false,
            }),
          },
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          if (err.detail?.errors) {
            this.outlineErrors = err.detail.errors;
          } else {
            this.outlineErrors = [err.detail || "Unable to approve outline."];
          }
          this.showToast("Outline failed validation before drafting.", "error");
          return;
        }
        this.isRunning = true;
        if (this.activeProject) {
          this.activeProject.stage = "DRAFTING";
        }
        this.activeTab = "pipeline";
        if (this.sseState !== "connected") {
          this.connectSSE(this.activeProjectId);
        }
        this.showToast(
          "Outline approved! Stage 5 Drafting & Critic Audit started.",
          "success",
        );
      } catch (err) {
        this.showToast(err.message || "Failed to approve outline.", "error");
      } finally {
        this.isApprovingOutline = false;
      }
    },

    // -----------------------------------------------------------------
    // Citations & Visual Assets Management
    // -----------------------------------------------------------------

    get filteredBibtexEntries() {
      const q = this.citationSearch.trim().toLowerCase();
      if (!q) return this.bibtexEntries;
      return this.bibtexEntries.filter((entry) => {
        const title = (entry.fields?.title || "").toLowerCase();
        const author = (entry.fields?.author || "").toLowerCase();
        const key = (entry.cite_key || "").toLowerCase();
        return key.includes(q) || title.includes(q) || author.includes(q);
      });
    },

    findResearchNote(citeKey) {
      return this.researchNotes.find((n) => n.cite_key === citeKey) || null;
    },

    async deleteCitation(citeKey) {
      if (!this.activeProjectId || !citeKey) return;
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/citations/${encodeURIComponent(citeKey)}`,
          { method: "DELETE" },
        );
        if (!res.ok) throw new Error("Failed to remove citation");
        await this.hydrateProjectState(this.activeProjectId);
        this.showToast(`Removed citation [@${citeKey}].`, "info");
      } catch (err) {
        this.showToast(err.message || "Could not delete citation.", "error");
      }
    },

    assetUrl(rawPath) {
      if (!this.activeProjectId || !rawPath) return "";
      const cleaned = rawPath
        .trim()
        .replace(/^\.\.\/assets\//, "")
        .replace(/^\.\/assets\//, "")
        .replace(/^assets\//, "")
        .replace(/^\/+/, "");
      return finecoApiUrl(
        `/api/projects/${this.activeProjectId}/assets/${cleaned}?v=${this.assetCacheBust}`,
      );
    },

    normalizeAssetPath(rawPath) {
      return String(rawPath || "")
        .trim()
        .replace(/\\/g, "/")
        .replace(/^\.\.\/assets\//, "assets/")
        .replace(/^\.\/assets\//, "assets/")
        .replace(/^\/+/, "");
    },

    getAssignedSectionsForAsset(relativePath) {
      const target = this.normalizeAssetPath(relativePath);
      const sections = this.outline?.sections || [];
      if (!target || sections.length === 0) return [];
      return sections.filter((sec) =>
        (sec.assigned_figures || []).some(
          (fig) => this.normalizeAssetPath(fig) === target,
        ),
      );
    },

    isAssetAssignedToSection(relativePath, sectionId) {
      const target = this.normalizeAssetPath(relativePath);
      const sec = (this.outline?.sections || []).find((s) => s.id === sectionId);
      if (!sec || !target) return false;
      return (sec.assigned_figures || []).some(
        (fig) => this.normalizeAssetPath(fig) === target,
      );
    },

    async assignFigureToSection(sectionId, figurePath, action = "add") {
      if (!this.activeProjectId || !sectionId || !figurePath) return;
      const normalizedPath = this.normalizeAssetPath(figurePath);
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/outline/assign-figure`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              section_id: sectionId,
              figure_path: normalizedPath,
              action,
            }),
          },
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Failed to update section figure");
        }
        const updatedOutline = await res.json();
        this.outline = updatedOutline;
        const verb = action === "remove" ? "Unpinned figure from" : "Pinned figure to";
        this.showToast(`${verb} ${sectionId}.`, "success");
      } catch (err) {
        this.showToast(
          err.message || "Unable to update figure assignment.",
          "error",
        );
      }
    },

    async deleteAsset(relativePath) {
      if (!this.activeProjectId || !relativePath) return;
      const subpath = relativePath
        .trim()
        .replace(/^assets\//, "")
        .replace(/^\/+/, "");
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/assets/${subpath}`,
          { method: "DELETE" },
        );
        if (!res.ok) throw new Error("Failed to delete asset");
        await this.hydrateProjectState(this.activeProjectId);
        this.showToast("Removed figure asset.", "info");
      } catch (err) {
        this.showToast(err.message || "Could not delete asset.", "error");
      }
    },

    // -----------------------------------------------------------------
    // Local Source Bibliographic Metadata Modal
    // -----------------------------------------------------------------

    async openSourceMetaModal(filename) {
      if (!this.activeProjectId || !filename) return;
      const cached = this.sourceMetadata?.[filename] || null;
      this.sourceMetaForm = {
        filename,
        cite_key: cached?.cite_key || "",
        authors: cached?.authors || "",
        year: cached?.year || "",
        title: cached?.title || "",
        publisher_or_journal: cached?.publisher_or_journal || "",
        source_type: cached?.source_type || "book",
      };
      this.showSourceMetaModal = true;
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/sources/${encodeURIComponent(filename)}/metadata`,
        );
        if (res.ok) {
          const data = await res.json();
          this.sourceMetadata[filename] = data;
          this.sourceMetaForm = {
            filename: data.filename || filename,
            cite_key: data.cite_key || "",
            authors: data.authors || "",
            year: data.year || "",
            title: data.title || "",
            publisher_or_journal: data.publisher_or_journal || "",
            source_type: data.source_type || "book",
          };
        }
      } catch (err) {
        console.warn("Unable to fetch source metadata:", err);
      }
    },

    async saveSourceMetadata() {
      if (!this.activeProjectId || !this.sourceMetaForm.filename || this.isSavingSourceMeta) {
        return;
      }
      this.isSavingSourceMeta = true;
      try {
        const filename = this.sourceMetaForm.filename;
        const payload = {
          authors: String(this.sourceMetaForm.authors || "").trim(),
          year: String(this.sourceMetaForm.year || "").trim(),
          title: String(this.sourceMetaForm.title || "").trim(),
          publisher_or_journal: String(this.sourceMetaForm.publisher_or_journal || "").trim(),
          source_type: this.sourceMetaForm.source_type || "book",
          cite_key: String(this.sourceMetaForm.cite_key || "").trim() || null,
        };
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/sources/${encodeURIComponent(filename)}/metadata`,
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          },
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Unable to save citation metadata.");
        }
        const updated = await res.json();
        this.sourceMetadata[filename] = updated;
        this.showSourceMetaModal = false;
        await this.hydrateProjectState(this.activeProjectId);
        this.showToast(
          `Updated citation [@${updated.cite_key}] and synced references.bib.`,
          "success",
          3600,
        );
      } catch (err) {
        this.showToast(err.message || "Unable to save source metadata.", "error");
      } finally {
        this.isSavingSourceMeta = false;
      }
    },

    // -----------------------------------------------------------------
    // Instant Manual Figure Replacement (0 LLM Calls)
    // -----------------------------------------------------------------

    async replaceProjectFigure(oldFigurePath, event) {
      const inputEl = event?.target;
      const file = inputEl?.files?.[0];
      if (!this.activeProjectId || !oldFigurePath || !file) return;
      this.isReplacingFigure = true;
      try {
        const formData = new FormData();
        formData.append("old_figure_path", this.normalizeAssetPath(oldFigurePath));
        formData.append("file", file);

        const res = await fetch(
          `/api/projects/${this.activeProjectId}/figures/replace`,
          {
            method: "POST",
            body: formData,
          },
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Unable to replace figure.");
        }
        const data = await res.json();
        this.assetCacheBust = Date.now();
        this.pdfCacheBust = Date.now();
        await this.hydrateProjectState(this.activeProjectId);
        this.showToast(
          `Replaced figure (${data.new_figure_path}) and updated PDF (0 LLM calls).`,
          "success",
          4000,
        );
      } catch (err) {
        this.showToast(err.message || "Failed to replace figure.", "error");
      } finally {
        this.isReplacingFigure = false;
        if (inputEl) inputEl.value = "";
      }
    },

    // -----------------------------------------------------------------
    // Fullscreen 2-Column Split Editor Controller (Phase 18)
    // -----------------------------------------------------------------

    countEditorProseWords(markdownText) {
      if (!markdownText || !String(markdownText).trim()) return 0;
      let body = String(markdownText);
      body = body.replace(/```[\s\S]*?```/g, " ");
      body = body.replace(/\$\$[\s\S]*?\$\$/g, " ");
      body = body.replace(/`[^`\n]+`/g, " ");
      body = body.replace(/!\[[^\]]*\]\([^)\n]+\)/g, " ");
      body = body.replace(/\[([^\]\n]+)\]\([^)\n]+\)/g, "$1");
      body = body.replace(/\{[^{}\n]+\}/g, " ");
      body = body.replace(/^[ \t]*#{1,6}[ \t]+/gm, "");
      body = body.replace(/^[ \t]*\|?[-:\s|]+\|?[ \t]*$/gm, " ");
      const matches = body.match(/[\p{L}\p{N}]+/gu);
      return matches ? matches.length : 0;
    },

    get activeSplitEditorSection() {
      return (
        (this.splitEditor.sections || []).find(
          (s) => s.section_id === this.splitEditor.activeSectionId,
        ) || null
      );
    },

    formatSplitSectionOptionTitle(sec, idx = 0) {
      if (!sec) return "";
      const rawTitle = String(sec.title || sec.section_id || "").trim();
      if (/^\d+(?:\.\d+)*\.?\s+/.test(rawTitle)) {
        return rawTitle;
      }
      return `${idx + 1}. ${rawTitle}`;
    },

    get activeSplitEditorSectionLabel() {
      const idx = (this.splitEditor.sections || []).findIndex(
        (s) => s.section_id === this.splitEditor.activeSectionId,
      );
      if (idx < 0) return "Select section to edit...";
      return this.formatSplitSectionOptionTitle(
        this.splitEditor.sections[idx],
        idx,
      );
    },

    isSplitSectionDirty(sectionId) {
      if (!sectionId) return false;
      const cur = this.splitEditor.buffers[sectionId];
      const saved = this.splitEditor.savedBuffers[sectionId];
      if (cur === undefined || saved === undefined) return false;
      return cur !== saved;
    },

    get splitEditorActiveWords() {
      return this.countEditorProseWords(this.splitEditor.content);
    },

    get splitEditorWordBudgetState() {
      const sec = this.activeSplitEditorSection;
      const target = Number(sec?.target_words || 0);
      const actual = this.splitEditorActiveWords;
      if (!target || target <= 0) {
        return { actual, target: 0, ratio: 0, status: "neutral" };
      }
      const ratio = actual / target;
      if (ratio >= 0.92 && ratio <= 1.12) {
        return { actual, target, ratio, status: "ok" };
      }
      if (ratio >= 0.8 && ratio <= 1.25) {
        return { actual, target, ratio, status: "warn" };
      }
      return { actual, target, ratio, status: "err" };
    },

    get splitEditorWordCounterText() {
      const st = this.splitEditorWordBudgetState;
      const actualStr = st.actual.toLocaleString("en-US");
      if (st.target > 0) {
        return `${actualStr} / ${st.target.toLocaleString("en-US")} words`;
      }
      return `${actualStr} words`;
    },

    get splitEditorWordCounterClass() {
      const st = this.splitEditorWordBudgetState.status;
      if (st === "ok") return "status-badge-ok";
      if (st === "warn") return "status-badge-warn";
      if (st === "err") return "status-badge-err";
      return "status-badge-neutral";
    },

    get splitEditorWordCounterTitle() {
      const st = this.splitEditorWordBudgetState;
      if (!st.target) return `Word count: ${st.actual}`;
      const pct = Math.round(st.ratio * 100);
      return `${pct}% of target budget (target 92%–112%: ${Math.floor(st.target * 0.92)}–${Math.floor(st.target * 1.12)} words)`;
    },

    get splitEditorPdfSrc() {
      if (!this.splitEditor.pdfUrl) return "";
      return this.splitEditor.pdfUrl;
    },

    get filteredSplitEditorCitations() {
      const q = String(this.splitEditor.citationQuery || "")
        .trim()
        .toLowerCase();
      const list = this.splitEditor.citations || [];
      if (!q) return list;
      return list.filter((c) => {
        const key = String(c.cite_key || "").toLowerCase();
        const author = String(c.author || "").toLowerCase();
        const year = String(c.year || "").toLowerCase();
        const title = String(c.title || "").toLowerCase();
        return (
          key.includes(q) ||
          author.includes(q) ||
          year.includes(q) ||
          title.includes(q)
        );
      });
    },

    clampSplitEditorLeftPct(rawPct) {
      const root = document.getElementById("split-editor-body");
      const totalWidth = root?.clientWidth || window.innerWidth || 1440;
      const minPct = Math.min(68, Math.max(32, (420 / totalWidth) * 100));
      const maxPct = Math.min(75, ((totalWidth - 360) / totalWidth) * 100);
      const val = Number(rawPct) || DEFAULT_SPLIT_EDITOR_LEFT_PCT;
      return Math.round(Math.max(minPct, Math.min(maxPct, val)) * 10) / 10;
    },

    async openSplitEditor(sectionId = null) {
      if (!this.activeProjectId) {
        this.showToast("Select a project before editing.", "warning");
        return;
      }

      // Restore persisted split width (default 52% Edit / 48% Preview)
      try {
        const savedPct = window.localStorage.getItem(SPLIT_EDITOR_STORAGE_KEY);
        if (savedPct) {
          this.splitEditor.leftPct = this.clampSplitEditorLeftPct(
            parseFloat(savedPct),
          );
        } else {
          this.splitEditor.leftPct = DEFAULT_SPLIT_EDITOR_LEFT_PCT;
        }
      } catch {
        this.splitEditor.leftPct = DEFAULT_SPLIT_EDITOR_LEFT_PCT;
      }

      this.splitEditor.loading = true;
      this.splitEditor.showCitationPopover = false;
      this.splitEditor.showImagePopover = false;
      this.splitEditor.showTablePopover = false;
      this.splitEditor.tableBuilder = {
        rows: 3,
        cols: 3,
        hoverRows: 0,
        hoverCols: 0,
        caption: "",
      };
      this.splitEditor.showSelectionMenu = false;
      this.splitEditor.refineResult = null;
      this.splitEditor.showVerifierIssues = false;
      this.splitEditor.verifierChecked = false;
      this.splitEditor.verifierIssues = [];
      this.closeDropdown();

      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/editor-state`,
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Unable to load editor state.");
        }
        const data = await res.json();
        const sections = Array.isArray(data.sections) ? data.sections : [];
        if (sections.length === 0) {
          this.showToast(
            "No draft sections available to edit yet.",
            "warning",
          );
          return;
        }

        this.splitEditor.language = data.language || "vi";
        this.splitEditor.sections = sections;
        this.splitEditor.citations = Array.isArray(data.citations)
          ? data.citations
          : [];
        this.splitEditor.figures = Array.isArray(data.figures)
          ? data.figures.map((fig) => ({
              ...fig,
              url: finecoApiUrl(fig?.url || ""),
            }))
          : [];
        this.splitEditor.pdfUrl = finecoApiUrl(data.pdf_url || "");
        this.splitEditor.hasMd = Boolean(data.has_md);
        this.splitEditor.hasDocx = Boolean(data.has_docx);
        if (data.preview && typeof data.preview === "object") {
          this.applyPreviewManifest(data.preview, this.activeProjectId);
        } else if (data.has_pdf) {
          this.fetchPreviewManifest(this.activeProjectId);
        }

        const buffers = {};
        const savedBuffers = {};
        this.splitEditor.historyBySection = {};
        for (const s of sections) {
          const initialText = s.markdown_content || "";
          buffers[s.section_id] = initialText;
          savedBuffers[s.section_id] = initialText;
          this.ensureSectionHistory(s.section_id, initialText);
        }
        this.splitEditor.buffers = buffers;
        this.splitEditor.savedBuffers = savedBuffers;
        this.splitEditor.historyVersion += 1;

        const targetSec =
          (sectionId &&
            sections.find((s) => s.section_id === sectionId)?.section_id) ||
          (this.splitEditor.activeSectionId &&
            sections.find(
              (s) => s.section_id === this.splitEditor.activeSectionId,
            )?.section_id) ||
          sections[0].section_id;

        this.splitEditor.activeSectionId = targetSec;
        this.splitEditor.content = buffers[targetSec] || "";
        this.splitEditor.isDirty = false;
        this.splitEditor.lastCursor = {
          start: this.splitEditor.content.length,
          end: this.splitEditor.content.length,
        };
        this.splitEditor.selection = {
          start: 0,
          end: 0,
          text: "",
          wordCount: 0,
        };
        this.splitEditor.open = true;

        this.$nextTick(() => {
          const ta = document.getElementById("split-editor-textarea");
          if (ta) ta.focus();
          if (this.previewManifest && this.previewManifest.pages?.length) {
            window.dispatchEvent(
              new CustomEvent("fineco-preview-updated", {
                detail: { ...this.previewManifest },
              }),
            );
          }
        });
      } catch (err) {
        console.error(err);
        this.showToast(
          err.message || "Unable to open split editor.",
          "error",
        );
      } finally {
        this.splitEditor.loading = false;
      }
    },

    async closeSplitEditor() {
      if (this.splitEditor.activeSectionId) {
        this.flushTypingBurst(this.splitEditor.activeSectionId);
      }
      const anyDirty = (this.splitEditor.sections || []).some((s) =>
        this.isSplitSectionDirty(s.section_id),
      );
      if (anyDirty) {
        const ok = window.confirm(
          "You have unsaved changes in the editor. Exit anyway?",
        );
        if (!ok) return;
      }
      for (const hist of Object.values(this.splitEditor.historyBySection || {})) {
        if (hist?.typingTimer) {
          clearTimeout(hist.typingTimer);
          hist.typingTimer = null;
        }
      }
      this.splitEditor.open = false;
      this.splitEditor.showCitationPopover = false;
      this.splitEditor.showImagePopover = false;
      this.splitEditor.showTablePopover = false;
      this.splitEditor.showSelectionMenu = false;
      this.splitEditor.refineResult = null;
      this.splitEditor.showVerifierIssues = false;
      this.closeDropdown("split_editor_section");
      if (this.activeProjectId) {
        await this.hydrateProjectState(this.activeProjectId);
      }
    },

    selectSplitEditorSection(sectionId) {
      if (!sectionId) return;
      // Persist current section's in-memory buffer & flush typing history before switching
      if (this.splitEditor.activeSectionId) {
        this.flushTypingBurst(this.splitEditor.activeSectionId);
        this.splitEditor.buffers[this.splitEditor.activeSectionId] =
          this.splitEditor.content;
      }
      this.splitEditor.activeSectionId = sectionId;
      this.splitEditor.content = this.splitEditor.buffers[sectionId] ?? "";
      this.ensureSectionHistory(sectionId, this.splitEditor.content);
      this.splitEditor.historyVersion += 1;
      this.splitEditor.isDirty = this.isSplitSectionDirty(sectionId);
      this.splitEditor.lastCursor = {
        start: this.splitEditor.content.length,
        end: this.splitEditor.content.length,
      };
      this.splitEditor.showCitationPopover = false;
      this.splitEditor.showImagePopover = false;
      this.splitEditor.showTablePopover = false;
      this.splitEditor.showSelectionMenu = false;
      this.splitEditor.refineResult = null;
      this.splitEditor.selection = { start: 0, end: 0, text: "", wordCount: 0 };
      this.splitEditor.verifierChecked = false;
      this.splitEditor.verifierIssues = [];
      this.splitEditor.showVerifierIssues = false;
      this.closeDropdown("split_editor_section");

      this.$nextTick(() => {
        const ta = document.getElementById("split-editor-textarea");
        if (ta) {
          ta.focus();
          ta.scrollTop = 0;
        }
      });
    },

    // -----------------------------------------------------------------
    // Split Editor Undo / Redo History & Native-Preserving Insert Engine
    // -----------------------------------------------------------------

    ensureSectionHistory(sectionId, initialContent = "") {
      if (!sectionId) return null;
      if (!this.splitEditor.historyBySection[sectionId]) {
        const text = String(initialContent ?? "");
        this.splitEditor.historyBySection[sectionId] = {
          undoStack: [],
          redoStack: [],
          lastCommitted: {
            content: text,
            start: text.length,
            end: text.length,
          },
          burstOpen: false,
          typingTimer: null,
          _nativeHistoryHandled: false,
        };
      }
      return this.splitEditor.historyBySection[sectionId];
    },

    get canSplitEditorUndo() {
      void this.splitEditor.historyVersion;
      const secId = this.splitEditor.activeSectionId;
      const hist = secId ? this.splitEditor.historyBySection[secId] : null;
      return Boolean(hist && hist.undoStack.length > 0);
    },

    get canSplitEditorRedo() {
      void this.splitEditor.historyVersion;
      const secId = this.splitEditor.activeSectionId;
      const hist = secId ? this.splitEditor.historyBySection[secId] : null;
      return Boolean(hist && hist.redoStack.length > 0);
    },

    captureEditorCursor() {
      const ta = document.getElementById("split-editor-textarea");
      if (!ta) return;
      const len = (ta.value || "").length;
      const start =
        typeof ta.selectionStart === "number" ? ta.selectionStart : len;
      const end =
        typeof ta.selectionEnd === "number" ? ta.selectionEnd : start;
      this.splitEditor.lastCursor = { start, end };
    },

    flushTypingBurst(secId = this.splitEditor.activeSectionId) {
      const hist = secId ? this.splitEditor.historyBySection[secId] : null;
      if (!hist) return;
      if (hist.typingTimer) {
        clearTimeout(hist.typingTimer);
        hist.typingTimer = null;
      }
      if (hist.burstOpen) {
        hist.burstOpen = false;
        const ta = document.getElementById("split-editor-textarea");
        const isCurrent = secId === this.splitEditor.activeSectionId;
        const content =
          isCurrent && ta
            ? ta.value
            : String(this.splitEditor.buffers[secId] ?? this.splitEditor.content ?? "");
        const start =
          isCurrent && ta ? (ta.selectionStart ?? content.length) : content.length;
        const end = isCurrent && ta ? (ta.selectionEnd ?? start) : start;
        hist.lastCommitted = { content, start, end };
      }
    },

    pushUndoSnapshot(secId, snapshot) {
      const hist = this.ensureSectionHistory(secId, snapshot?.content || "");
      if (!hist || !snapshot) return;
      const nextContent = String(snapshot.content ?? "");
      const top = hist.undoStack[hist.undoStack.length - 1];
      if (top && top.content === nextContent) {
        return;
      }
      hist.undoStack.push({
        content: nextContent,
        start: Number(snapshot.start ?? 0),
        end: Number(snapshot.end ?? 0),
      });
      if (hist.undoStack.length > 120) {
        hist.undoStack.shift();
      }
      hist.redoStack = [];
      this.splitEditor.historyVersion += 1;
    },

    syncSplitEditorStateFromContent(
      newContent,
      secId = this.splitEditor.activeSectionId,
    ) {
      const text = String(newContent ?? "");
      this.splitEditor.content = text;
      if (!secId) return;
      this.splitEditor.buffers[secId] = text;
      this.splitEditor.isDirty = this.isSplitSectionDirty(secId);
      const sec = (this.splitEditor.sections || []).find(
        (s) => s.section_id === secId,
      );
      if (sec) {
        sec.actual_words = this.countEditorProseWords(text);
      }
    },

    restoreHistorySnapshot(snapshot, secId) {
      const ta = document.getElementById("split-editor-textarea");
      const text = String(snapshot?.content ?? "");
      const start = Math.max(
        0,
        Math.min(text.length, Number(snapshot?.start ?? text.length)),
      );
      const end = Math.max(
        start,
        Math.min(text.length, Number(snapshot?.end ?? start)),
      );

      this.splitEditor._applyingProgrammaticEdit = true;
      try {
        if (ta) {
          const prevScrollTop = ta.scrollTop;
          ta.value = text;
          ta.focus({ preventScroll: true });
          ta.setSelectionRange(start, end);
          ta.scrollTop = prevScrollTop;
        }
        this.syncSplitEditorStateFromContent(text, secId);
        this.splitEditor.lastCursor = { start, end };
        this.splitEditor.showSelectionMenu = false;
        this.splitEditor.refineResult = null;
        this.splitEditor.selection = { start: 0, end: 0, text: "", wordCount: 0 };
        const hist = this.ensureSectionHistory(secId, text);
        if (hist) {
          hist.lastCommitted = { content: text, start, end };
        }
      } finally {
        this.splitEditor._applyingProgrammaticEdit = false;
      }
    },

    undoSplitEditor() {
      const secId = this.splitEditor.activeSectionId;
      if (!secId) return;
      this.flushTypingBurst(secId);
      const hist = this.splitEditor.historyBySection[secId];
      if (!hist || hist.undoStack.length === 0) return;

      const ta = document.getElementById("split-editor-textarea");
      const currentVal = ta ? ta.value : String(this.splitEditor.content || "");
      const curStart = ta
        ? (ta.selectionStart ?? currentVal.length)
        : currentVal.length;
      const curEnd = ta ? (ta.selectionEnd ?? curStart) : curStart;

      const target = hist.undoStack.pop();
      hist.redoStack.push({
        content: currentVal,
        start: curStart,
        end: curEnd,
      });
      if (hist.redoStack.length > 120) {
        hist.redoStack.shift();
      }
      this.splitEditor.historyVersion += 1;

      this.restoreHistorySnapshot(target, secId);
    },

    redoSplitEditor() {
      const secId = this.splitEditor.activeSectionId;
      if (!secId) return;
      this.flushTypingBurst(secId);
      const hist = this.splitEditor.historyBySection[secId];
      if (!hist || hist.redoStack.length === 0) return;

      const ta = document.getElementById("split-editor-textarea");
      const currentVal = ta ? ta.value : String(this.splitEditor.content || "");
      const curStart = ta
        ? (ta.selectionStart ?? currentVal.length)
        : currentVal.length;
      const curEnd = ta ? (ta.selectionEnd ?? curStart) : curStart;

      const target = hist.redoStack.pop();
      hist.undoStack.push({
        content: currentVal,
        start: curStart,
        end: curEnd,
      });
      if (hist.undoStack.length > 120) {
        hist.undoStack.shift();
      }
      this.splitEditor.historyVersion += 1;

      this.restoreHistorySnapshot(target, secId);
    },

    applyEditorTextChange(start, end, replacementText, options = {}) {
      const secId = this.splitEditor.activeSectionId;
      const ta = document.getElementById("split-editor-textarea");
      const currentVal = ta ? ta.value : String(this.splitEditor.content || "");
      const safeStart = Math.max(
        0,
        Math.min(currentVal.length, Number(start) || 0),
      );
      const safeEnd = Math.max(
        safeStart,
        Math.min(currentVal.length, Number(end) || safeStart),
      );
      const insertStr = String(replacementText ?? "");
      const expectedVal =
        currentVal.slice(0, safeStart) + insertStr + currentVal.slice(safeEnd);

      if (secId) {
        this.flushTypingBurst(secId);
        this.pushUndoSnapshot(secId, {
          content: currentVal,
          start: safeStart,
          end: safeEnd,
        });
      }

      if (!ta) {
        this.syncSplitEditorStateFromContent(expectedVal, secId);
        const hist = this.ensureSectionHistory(secId, expectedVal);
        if (hist) {
          const cursor = safeStart + insertStr.length;
          hist.lastCommitted = {
            content: expectedVal,
            start: cursor,
            end: cursor,
          };
        }
        return;
      }

      const prevScrollTop = ta.scrollTop;
      const preserveScroll = Boolean(options.preserveScroll);

      this.splitEditor._applyingProgrammaticEdit = true;
      try {
        ta.focus({ preventScroll: preserveScroll });
        ta.setSelectionRange(safeStart, safeEnd);

        let execSucceeded = false;
        try {
          if (typeof document.execCommand === "function") {
            execSucceeded = document.execCommand("insertText", false, insertStr);
          }
        } catch {
          execSucceeded = false;
        }

        if (!execSucceeded || ta.value !== expectedVal) {
          if (typeof ta.setRangeText === "function") {
            ta.setRangeText(insertStr, safeStart, safeEnd, "end");
          } else {
            ta.value = expectedVal;
          }
        }

        const finalVal = ta.value;
        const nextCursor =
          typeof options.cursorPos === "number"
            ? Math.max(0, Math.min(finalVal.length, options.cursorPos))
            : safeStart + insertStr.length;

        this.syncSplitEditorStateFromContent(finalVal, secId);
        this.splitEditor.lastCursor = { start: nextCursor, end: nextCursor };

        const hist = this.ensureSectionHistory(secId, finalVal);
        if (hist) {
          hist.lastCommitted = {
            content: finalVal,
            start: nextCursor,
            end: nextCursor,
          };
        }

        ta.setSelectionRange(nextCursor, nextCursor);
        if (preserveScroll) {
          ta.scrollTop = prevScrollTop;
        }
      } finally {
        this.splitEditor._applyingProgrammaticEdit = false;
      }
    },

    handleSplitEditorInput(event = null) {
      const secId = this.splitEditor.activeSectionId;
      if (!secId || this.splitEditor._applyingProgrammaticEdit) return;

      const ta = document.getElementById("split-editor-textarea");
      const currentVal = ta ? ta.value : String(this.splitEditor.content || "");
      const curStart = ta
        ? (ta.selectionStart ?? currentVal.length)
        : currentVal.length;
      const curEnd = ta ? (ta.selectionEnd ?? curStart) : curStart;
      this.splitEditor.lastCursor = { start: curStart, end: curEnd };

      const prevContent = String(
        this.splitEditor.buffers[secId] ?? this.splitEditor.content ?? "",
      );
      const hist = this.ensureSectionHistory(secId, prevContent);
      const inputType = event?.inputType || "";

      if (inputType === "historyUndo") {
        hist._nativeHistoryHandled = true;
        if (hist.typingTimer) {
          clearTimeout(hist.typingTimer);
          hist.typingTimer = null;
        }
        hist.burstOpen = false;
        if (prevContent !== currentVal) {
          hist.redoStack.push({
            content: prevContent,
            start: hist.lastCommitted.start,
            end: hist.lastCommitted.end,
          });
          if (hist.redoStack.length > 120) {
            hist.redoStack.shift();
          }
        }
        for (let i = hist.undoStack.length - 1; i >= 0; i--) {
          if (hist.undoStack[i].content === currentVal) {
            hist.undoStack = hist.undoStack.slice(0, i);
            break;
          }
        }
        hist.lastCommitted = {
          content: currentVal,
          start: curStart,
          end: curEnd,
        };
        this.splitEditor.historyVersion += 1;
      } else if (inputType === "historyRedo") {
        hist._nativeHistoryHandled = true;
        if (hist.typingTimer) {
          clearTimeout(hist.typingTimer);
          hist.typingTimer = null;
        }
        hist.burstOpen = false;
        if (prevContent !== currentVal) {
          hist.undoStack.push({
            content: prevContent,
            start: hist.lastCommitted.start,
            end: hist.lastCommitted.end,
          });
          if (hist.undoStack.length > 120) {
            hist.undoStack.shift();
          }
        }
        for (let i = hist.redoStack.length - 1; i >= 0; i--) {
          if (hist.redoStack[i].content === currentVal) {
            hist.redoStack = hist.redoStack.slice(0, i);
            break;
          }
        }
        hist.lastCommitted = {
          content: currentVal,
          start: curStart,
          end: curEnd,
        };
        this.splitEditor.historyVersion += 1;
      } else {
        hist._nativeHistoryHandled = true;
        if (!hist.burstOpen && hist.lastCommitted.content !== currentVal) {
          this.pushUndoSnapshot(secId, hist.lastCommitted);
          hist.burstOpen = true;
        }
        if (hist.typingTimer) {
          clearTimeout(hist.typingTimer);
        }
        hist.typingTimer = setTimeout(() => {
          hist.typingTimer = null;
          hist.burstOpen = false;
          const liveTa = document.getElementById("split-editor-textarea");
          const isCurrent = this.splitEditor.activeSectionId === secId;
          const liveVal =
            isCurrent && liveTa
              ? liveTa.value
              : String(this.splitEditor.buffers[secId] ?? "");
          const liveStart =
            isCurrent && liveTa
              ? (liveTa.selectionStart ?? liveVal.length)
              : liveVal.length;
          const liveEnd =
            isCurrent && liveTa ? (liveTa.selectionEnd ?? liveStart) : liveStart;
          hist.lastCommitted = {
            content: liveVal,
            start: liveStart,
            end: liveEnd,
          };
        }, 500);
      }

      this.syncSplitEditorStateFromContent(currentVal, secId);
    },

    handleSplitEditorKeydown(event) {
      const mod = event.ctrlKey || event.metaKey;
      const key = String(event.key || "").toLowerCase();

      if (mod && !event.altKey && key === "s") {
        event.preventDefault();
        this.saveSplitEditorSection();
        return;
      }

      // Never block native Ctrl+Z / Cmd+Z or Ctrl+Y / Ctrl+Shift+Z.
      // Let the browser execute native undo/redo first; if its native stack is empty
      // (e.g., after switching sections or using toolbar Undo/Redo), fall back to JS history.
      if (mod && !event.altKey && (key === "z" || key === "y")) {
        const secId = this.splitEditor.activeSectionId;
        const ta = event.target;
        if (!secId || !ta) return;
        const hist = this.ensureSectionHistory(secId, ta.value);
        if (!hist) return;

        const isRedo = key === "y" || (key === "z" && event.shiftKey);
        const beforeVal = ta.value;
        hist._nativeHistoryHandled = false;

        setTimeout(() => {
          if (this.splitEditor.activeSectionId !== secId) return;
          if (hist._nativeHistoryHandled || ta.value !== beforeVal) return;
          if (isRedo && this.canSplitEditorRedo) {
            this.redoSplitEditor();
          } else if (!isRedo && this.canSplitEditorUndo) {
            this.undoSplitEditor();
          }
        }, 0);
      }
    },

    startSplitEditorResize(event) {
      if (!this.isDesktop) return;
      if (this.splitEditor._resizeCleanup) {
        this.splitEditor._resizeCleanup();
      }
      const root = document.getElementById("split-editor-body");
      const totalWidth = root?.clientWidth || window.innerWidth || 1440;
      const startX = event.clientX;
      const startLeftPx = (this.splitEditor.leftPct / 100) * totalWidth;

      this.splitEditor.resizing = true;
      document.body.classList.add("is-resizing-panes");

      const onMouseMove = (moveEvt) => {
        const dx = moveEvt.clientX - startX;
        const nextPx = startLeftPx + dx;
        const nextPct = (nextPx / totalWidth) * 100;
        this.splitEditor.leftPct = this.clampSplitEditorLeftPct(nextPct);
      };

      const cleanup = () => {
        window.removeEventListener("mousemove", onMouseMove);
        window.removeEventListener("mouseup", cleanup);
        window.removeEventListener("blur", cleanup);
        document.body.classList.remove("is-resizing-panes");
        this.splitEditor.resizing = false;
        this.splitEditor._resizeCleanup = null;
        try {
          window.localStorage.setItem(
            SPLIT_EDITOR_STORAGE_KEY,
            String(this.splitEditor.leftPct),
          );
        } catch {
          // Ignore storage quota errors
        }
      };

      this.splitEditor._resizeCleanup = cleanup;
      window.addEventListener("mousemove", onMouseMove);
      window.addEventListener("mouseup", cleanup);
      window.addEventListener("blur", cleanup);
    },

    resetSplitEditorWidth() {
      this.splitEditor.leftPct = this.clampSplitEditorLeftPct(
        DEFAULT_SPLIT_EDITOR_LEFT_PCT,
      );
      try {
        window.localStorage.setItem(
          SPLIT_EDITOR_STORAGE_KEY,
          String(this.splitEditor.leftPct),
        );
      } catch {
        // Ignore storage errors
      }
    },

    insertTextAtEditorCursor(snippet, options = {}) {
      const ta = document.getElementById("split-editor-textarea");
      const val = ta ? ta.value : String(this.splitEditor.content || "");
      const start =
        ta && typeof ta.selectionStart === "number"
          ? ta.selectionStart
          : (this.splitEditor.lastCursor?.start ?? val.length);
      const end =
        ta && typeof ta.selectionEnd === "number"
          ? ta.selectionEnd
          : (this.splitEditor.lastCursor?.end ?? start);
      this.applyEditorTextChange(start, end, snippet, options);
    },

    wrapBlockSnippetWithBlankLines(blockText) {
      const ta = document.getElementById("split-editor-textarea");
      const val = ta ? ta.value : String(this.splitEditor.content || "");
      const start =
        ta && typeof ta.selectionStart === "number"
          ? ta.selectionStart
          : (this.splitEditor.lastCursor?.start ?? val.length);
      const end =
        ta && typeof ta.selectionEnd === "number"
          ? ta.selectionEnd
          : (this.splitEditor.lastCursor?.end ?? start);

      const before = val.slice(0, start);
      const after = val.slice(end);

      let leading = "\n\n";
      if (before.length === 0) {
        leading = "";
      } else if (before.endsWith("\n\n")) {
        leading = "";
      } else if (before.endsWith("\n")) {
        leading = "\n";
      }

      let trailing = "\n\n";
      if (after.startsWith("\n\n")) {
        trailing = "";
      } else if (after.startsWith("\n")) {
        trailing = "\n";
      }

      return `${leading}${blockText}${trailing}`;
    },

    toggleSplitCitationPopover() {
      this.captureEditorCursor();
      this.splitEditor.showImagePopover = false;
      this.splitEditor.showTablePopover = false;
      this.splitEditor.showCitationPopover =
        !this.splitEditor.showCitationPopover;
      if (this.splitEditor.showCitationPopover) {
        this.$nextTick(() => {
          const inp = document.getElementById("split-editor-cite-search");
          if (inp) inp.focus();
        });
      }
    },

    insertCitationAtCursor(citeKey) {
      if (!citeKey) return;
      const page = String(this.splitEditor.citationPage || "").trim();
      const locPrefix = this.splitEditor.language === "en" ? "p." : "tr.";
      const token = page
        ? `[@${citeKey}, ${locPrefix} ${page}]`
        : `[@${citeKey}]`;
      this.insertTextAtEditorCursor(token);
      this.splitEditor.showCitationPopover = false;
      this.splitEditor.citationPage = "";
    },

    toggleSplitImagePopover() {
      this.captureEditorCursor();
      this.splitEditor.showCitationPopover = false;
      this.splitEditor.showTablePopover = false;
      this.splitEditor.showImagePopover = !this.splitEditor.showImagePopover;
    },

    toggleSplitTablePopover() {
      this.captureEditorCursor();
      this.splitEditor.showCitationPopover = false;
      this.splitEditor.showImagePopover = false;
      this.splitEditor.tableBuilder.hoverRows = 0;
      this.splitEditor.tableBuilder.hoverCols = 0;
      this.splitEditor.showTablePopover = !this.splitEditor.showTablePopover;
    },

    get activeTablePickerDims() {
      const tb = this.splitEditor.tableBuilder;
      const rows = tb.hoverRows > 0 ? tb.hoverRows : tb.rows;
      const cols = tb.hoverCols > 0 ? tb.hoverCols : tb.cols;
      return {
        rows: Math.max(2, Math.min(6, Number(rows) || 3)),
        cols: Math.max(2, Math.min(5, Number(cols) || 3)),
      };
    },

    hoverTablePickerCell(r, c) {
      this.splitEditor.tableBuilder.hoverRows = Math.max(2, Math.min(6, Number(r) || 2));
      this.splitEditor.tableBuilder.hoverCols = Math.max(2, Math.min(5, Number(c) || 2));
    },

    resetTablePickerHover() {
      this.splitEditor.tableBuilder.hoverRows = 0;
      this.splitEditor.tableBuilder.hoverCols = 0;
    },

    selectTablePickerCell(r, c) {
      this.splitEditor.tableBuilder.rows = Math.max(2, Math.min(6, Number(r) || 2));
      this.splitEditor.tableBuilder.cols = Math.max(2, Math.min(5, Number(c) || 2));
    },

    buildAlignedMarkdownTable(rows = 3, cols = 3, caption = "") {
      const safeRows = Math.max(2, Math.min(6, Number(rows) || 3));
      const safeCols = Math.max(2, Math.min(5, Number(cols) || 3));
      const isEn = this.splitEditor.language === "en";

      const headers = [];
      for (let c = 0; c < safeCols; c++) {
        if (c === 0) {
          headers.push(isEn ? "Metric" : "Chỉ tiêu");
        } else {
          headers.push(isEn ? `Column ${c + 1}` : `Cột ${c + 1}`);
        }
      }

      const bodyRows = [];
      for (let r = 1; r < safeRows; r++) {
        const row = [];
        for (let c = 0; c < safeCols; c++) {
          if (c === 0) {
            row.push(isEn ? `Row ${r}` : `Mục ${r}`);
          } else {
            row.push(isEn ? "Value" : "Giá trị");
          }
        }
        bodyRows.push(row);
      }

      const colWidths = headers.map((h, c) =>
        Math.max(
          4,
          h.length,
          ...bodyRows.map((row) => String(row[c] || "").length),
        ),
      );

      const formatRow = (cells) =>
        `| ${cells
          .map((cell, c) => String(cell).padEnd(colWidths[c], " "))
          .join(" | ")} |`;

      const separatorLine = `| ${colWidths
        .map((w, c) =>
          c === 0
            ? ":" + "-".repeat(Math.max(3, w - 1))
            : "-".repeat(Math.max(3, w - 1)) + ":",
        )
        .join(" | ")} |`;

      const tableLines = [
        formatRow(headers),
        separatorLine,
        ...bodyRows.map((row) => formatRow(row)),
      ];

      const cleanCaption = String(caption || "").trim();
      const body = tableLines.join("\n");
      return cleanCaption ? `**${cleanCaption}**\n\n${body}` : body;
    },

    insertSelectedMarkdownTable() {
      const tb = this.splitEditor.tableBuilder;
      const rows = Math.max(2, Math.min(6, Number(tb.rows) || 3));
      const cols = Math.max(2, Math.min(5, Number(tb.cols) || 3));
      const caption = String(tb.caption || "").trim();

      const block = this.buildAlignedMarkdownTable(rows, cols, caption);
      const snippet = this.wrapBlockSnippetWithBlankLines(block);
      this.insertTextAtEditorCursor(snippet);
      this.splitEditor.showTablePopover = false;
      this.splitEditor.tableBuilder.caption = "";
      this.splitEditor.tableBuilder.hoverRows = 0;
      this.splitEditor.tableBuilder.hoverCols = 0;
      this.showToast(`Inserted Markdown table (${rows}×${cols}).`, "info", 2200);
    },

    insertMarkdownTableAtCursor(rows = 3, cols = 3, caption = "") {
      this.splitEditor.tableBuilder.rows = Math.max(2, Math.min(6, Number(rows) || 3));
      this.splitEditor.tableBuilder.cols = Math.max(2, Math.min(5, Number(cols) || 3));
      this.splitEditor.tableBuilder.caption = String(caption || "");
      this.insertSelectedMarkdownTable();
    },

    insertFigureMarkdownAtCursor(relPath, caption = "") {
      if (!relPath) return;
      const fallbackCaption =
        this.splitEditor.language === "en" ? "Figure" : "Biểu đồ minh họa";
      const cleanCap = String(caption || fallbackCaption).trim();
      const snippet = this.wrapBlockSnippetWithBlankLines(
        `![${cleanCap}](${relPath})`,
      );
      this.insertTextAtEditorCursor(snippet);
      this.splitEditor.showImagePopover = false;
    },

    async uploadCustomFigureInEditor(event) {
      const inputEl = event?.target;
      const file = inputEl?.files?.[0];
      if (!this.activeProjectId || !file || this.splitEditor.isUploadingFigure) {
        return;
      }
      this.splitEditor.isUploadingFigure = true;
      try {
        const formData = new FormData();
        formData.append("file", file);
        formData.append(
          "caption",
          String(this.splitEditor.uploadFigureCaption || "").trim(),
        );
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/editor/upload-figure`,
          {
            method: "POST",
            body: formData,
          },
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Unable to upload image.");
        }
        const data = await res.json();
        this.assetCacheBust = Date.now();
        this.splitEditor.figures.unshift({
          filename: data.filename,
          relative_path: data.relative_path,
          category: "custom",
          description: data.asset?.description || data.filename,
          url: data.url,
        });
        const snippet = this.wrapBlockSnippetWithBlankLines(data.markdown);
        this.insertTextAtEditorCursor(snippet);
        this.splitEditor.uploadFigureCaption = "";
        this.splitEditor.showImagePopover = false;
        this.showToast(
          `Saved image to ${data.relative_path} and inserted at cursor.`,
          "success",
          3400,
        );
      } catch (err) {
        this.showToast(err.message || "Failed to upload image.", "error");
      } finally {
        this.splitEditor.isUploadingFigure = false;
        if (inputEl) inputEl.value = "";
      }
    },

    async replaceFigureInEditor(oldFigurePath, event) {
      await this.replaceProjectFigure(oldFigurePath, event);
      // Reload editor-state figures & PDF preview cleanly while preserving unsaved text buffer
      if (!this.activeProjectId) return;
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/editor-state`,
        );
        if (res.ok) {
          const data = await res.json();
          this.splitEditor.figures = Array.isArray(data.figures)
            ? data.figures.map((fig) => ({
                ...fig,
                url: finecoApiUrl(fig?.url || ""),
              }))
            : this.splitEditor.figures;
          if (data.preview && typeof data.preview === "object") {
            this.applyPreviewManifest(data.preview, this.activeProjectId);
          } else if (data.pdf_url) {
            this.splitEditor.pdfUrl = finecoApiUrl(data.pdf_url);
            this.fetchPreviewManifest(this.activeProjectId);
          }
          // Sync updated image path in current section if not dirty
          const updatedSec = (data.sections || []).find(
            (s) => s.section_id === this.splitEditor.activeSectionId,
          );
          if (updatedSec && !this.splitEditor.isDirty) {
            const refreshedContent = updatedSec.markdown_content || "";
            this.splitEditor.content = refreshedContent;
            this.splitEditor.buffers[updatedSec.section_id] = refreshedContent;
            this.splitEditor.savedBuffers[updatedSec.section_id] = refreshedContent;
            const hist = this.ensureSectionHistory(
              updatedSec.section_id,
              refreshedContent,
            );
            if (hist) {
              hist.lastCommitted = {
                content: refreshedContent,
                start: refreshedContent.length,
                end: refreshedContent.length,
              };
            }
          }
        }
      } catch (err) {
        console.warn("Unable to refresh editor state after figure replace:", err);
      }
    },

    async normalizeSplitEditorText() {
      if (
        !this.activeProjectId ||
        this.splitEditor.isNormalizing ||
        !this.splitEditor.content.trim()
      ) {
        return;
      }
      this.splitEditor.isNormalizing = true;
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/editor/normalize-text`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              markdown_content: this.splitEditor.content,
            }),
          },
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Unable to normalize text.");
        }
        const data = await res.json();
        if (data.changed) {
          const ta = document.getElementById("split-editor-textarea");
          const currentVal = ta ? ta.value : String(this.splitEditor.content || "");
          this.applyEditorTextChange(0, currentVal.length, data.markdown_content, {
            preserveScroll: true,
          });
          this.showToast(
            "Normalized headings, semicolon chains, and long dashes.",
            "success",
            3600,
          );
        } else {
          this.showToast(
            "Text formatting is already clean.",
            "info",
            2600,
          );
        }
      } catch (err) {
        this.showToast(err.message || "Failed to normalize text.", "error");
      } finally {
        this.splitEditor.isNormalizing = false;
      }
    },

    handleEditorSelectionChange() {
      const ta = document.getElementById("split-editor-textarea");
      if (!ta) return;
      const start = ta.selectionStart ?? 0;
      const end = ta.selectionEnd ?? 0;
      this.splitEditor.lastCursor = { start, end };
      const rawSelected =
        end > start ? (ta.value || this.splitEditor.content || "").slice(start, end) : "";
      const trimmed = rawSelected.trim();
      if (trimmed.length >= 6) {
        const words = trimmed.split(/\s+/).filter(Boolean).length;
        this.splitEditor.selection = {
          start,
          end,
          text: rawSelected,
          wordCount: words,
        };
        this.splitEditor.showSelectionMenu = true;
      } else {
        this.splitEditor.selection = { start, end, text: "", wordCount: 0 };
        if (!this.splitEditor.isRefining) {
          this.splitEditor.showSelectionMenu = false;
        }
      }
    },

    openRefineMenuFromToolbar() {
      this.handleEditorSelectionChange();
      if (!this.splitEditor.selection.text) {
        this.showToast(
          "Highlight a passage in the editor before using AI Refine.",
          "warning",
          3400,
        );
        return;
      }
      this.splitEditor.showSelectionMenu = true;
    },

    async runRefineSelection(instruction) {
      const cleanInstr = String(instruction || "").trim();
      const sel = this.splitEditor.selection;
      if (!this.activeProjectId || !sel.text || !cleanInstr || this.splitEditor.isRefining) {
        return;
      }
      this.splitEditor.isRefining = true;
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/editor/refine-selection`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              section_id: this.splitEditor.activeSectionId,
              selected_text: sel.text,
              instruction: cleanInstr,
            }),
          },
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Unable to refine selection.");
        }
        const data = await res.json();
        this.splitEditor.refineResult = {
          original_text: sel.text,
          revised_text: data.revised_text || sel.text,
          preserved_citations: Array.isArray(data.preserved_citations)
            ? data.preserved_citations
            : [],
          start: sel.start,
          end: sel.end,
        };
        this.splitEditor.showSelectionMenu = false;
        this.splitEditor.customRefineInstruction = "";
      } catch (err) {
        this.showToast(
          err.message || "Failed to refine selected passage.",
          "error",
          4500,
        );
      } finally {
        this.splitEditor.isRefining = false;
      }
    },

    applyRefinedSelection() {
      const rr = this.splitEditor.refineResult;
      if (!rr) return;
      const ta = document.getElementById("split-editor-textarea");
      const val = ta ? ta.value : String(this.splitEditor.content || "");
      let replaceStart = -1;
      let replaceEnd = -1;
      if (val.slice(rr.start, rr.end) === rr.original_text) {
        replaceStart = rr.start;
        replaceEnd = rr.end;
      } else {
        const idx = val.indexOf(rr.original_text);
        if (idx >= 0) {
          replaceStart = idx;
          replaceEnd = idx + rr.original_text.length;
        }
      }
      if (replaceStart >= 0 && replaceEnd >= replaceStart) {
        this.applyEditorTextChange(replaceStart, replaceEnd, rr.revised_text, {
          preserveScroll: true,
        });
      }
      this.splitEditor.refineResult = null;
      this.splitEditor.selection = { start: 0, end: 0, text: "", wordCount: 0 };
      this.showToast("Applied refinement to section.", "success", 2800);
    },

    cancelRefinedSelection() {
      this.splitEditor.refineResult = null;
    },

    reloadSplitEditorPdfPreservingHash(newPdfUrl) {
      if (!newPdfUrl) return;
      this.splitEditor.pdfUrl = String(newPdfUrl).split("#")[0];
    },

    async saveSplitEditorSection() {
      const secId = this.splitEditor.activeSectionId;
      if (!this.activeProjectId || !secId || this.splitEditor.isSaving) return;
      const content = String(this.splitEditor.content || "").trim();
      if (!content) {
        this.showToast("Section content cannot be empty.", "warning");
        return;
      }

      this.splitEditor.isSaving = true;
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/editor/save-section`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              section_id: secId,
              markdown_content: content,
            }),
          },
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Unable to save and compile PDF.");
        }
        const data = await res.json();

        this.splitEditor.buffers[secId] = this.splitEditor.content;
        this.splitEditor.savedBuffers[secId] = this.splitEditor.content;
        this.splitEditor.isDirty = false;
        this.splitEditor.verifierChecked = true;
        this.splitEditor.verifierPassed = Boolean(data.verifier_passed);
        this.splitEditor.verifierIssues = Array.isArray(data.issues)
          ? data.issues
          : [];

        const secObj = this.activeSplitEditorSection;
        if (secObj) {
          secObj.markdown_content = this.splitEditor.content;
          secObj.actual_words = Number(data.actual_words || 0);
        }
        const mainDraft = (this.drafts || []).find((d) => d.section_id === secId);
        if (mainDraft) {
          mainDraft.content_md = this.splitEditor.content;
          mainDraft.word_count = Number(data.actual_words || 0);
        }

        if (data.exports) {
          this.exports.pdf = Boolean(data.exports.pdf);
          this.exports.md = Boolean(data.exports.md);
          this.exports.docx = Boolean(data.exports.docx);
          this.splitEditor.hasMd = Boolean(data.exports.md);
          this.splitEditor.hasDocx = Boolean(data.exports.docx);
        }
        this.pdfCacheBust = Date.now();
        if (data.preview && typeof data.preview === "object") {
          this.applyPreviewManifest(data.preview, this.activeProjectId);
        } else if (data.pdf_url) {
          this.splitEditor.pdfUrl = data.pdf_url;
          await this.fetchPreviewManifest(this.activeProjectId);
        }

        this.showToast(
          data.pdf_url
            ? `Saved ${secId} (${data.actual_words} words) and recompiled PDF / Word.`
            : `Saved ${secId} (${data.actual_words} words) and updated Markdown / Word.`,
          data.verifier_passed ? "success" : "warning",
          3600,
        );
      } catch (err) {
        console.error(err);
        this.showToast(
          err.message || "Failed to save and compile section.",
          "error",
          4800,
        );
      } finally {
        this.splitEditor.isSaving = false;
      }
    },

    // Legacy direct draft helpers retained for backward compatibility
    startEditingDraft(sec) {
      if (!sec || !sec.section_id) return;
      this.openSplitEditor(sec.section_id);
    },

    cancelEditingDraft() {
      this.editingDraftSectionId = "";
      this.draftEditBuffer = "";
    },

    async saveEditedDraft(sectionId) {
      if (!this.activeProjectId || !sectionId || this.isSavingDraft) return;
      const content = String(this.draftEditBuffer || "").trim();
      if (!content) {
        this.showToast("Section content cannot be empty.", "warning");
        return;
      }
      this.isSavingDraft = true;
      try {
        const res = await fetch(
          `/api/projects/${this.activeProjectId}/drafts/${encodeURIComponent(sectionId)}`,
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ content_md: content }),
          },
        );
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Unable to save section changes.");
        }
        this.editingDraftSectionId = "";
        this.draftEditBuffer = "";
        this.pdfCacheBust = Date.now();
        await this.hydrateProjectState(this.activeProjectId);
        this.showToast(
          `Saved ${sectionId} and recompiled PDF / DOCX.`,
          "success",
          3600,
        );
      } catch (err) {
        this.showToast(err.message || "Failed to save section.", "error");
      } finally {
        this.isSavingDraft = false;
      }
    },

    // -----------------------------------------------------------------
    // Critic Audit Helpers
    // -----------------------------------------------------------------

    get criticGroupedBySection() {
      const groups = {};
      for (const report of this.criticLogs) {
        if (!groups[report.section_id]) {
          groups[report.section_id] = [];
        }
        groups[report.section_id].push(report);
      }
      return Object.entries(groups).map(([sectionId, reports]) => {
        const sorted = [...reports].sort((a, b) => b.iteration - a.iteration);
        const secMeta = this.drafts.find((d) => d.section_id === sectionId);
        return {
          sectionId,
          title: secMeta?.title || sectionId,
          latest: sorted[0],
          history: sorted,
        };
      });
    },

    // -----------------------------------------------------------------
    // Stepper & Preview Helpers
    // -----------------------------------------------------------------

    getStepState(stepIndex) {
      const stage = this.activeProject?.stage || "INPUT";
      if (stage === "FAILED") {
        let failedStage = this.activeProject?.failed_stage;
        if (!failedStage) {
          if (
            this.drafts.some((d) => d.content_md) ||
            this.criticLogs.length > 0
          ) {
            failedStage = "DRAFTING";
          } else if (this.outline) {
            failedStage = "AWAITING_OUTLINE_APPROVAL";
          } else if (this.researchNotes.length > 0) {
            failedStage = "RESEARCH";
          } else if (this.executionPlan) {
            failedStage = "PLANNING";
          } else {
            failedStage = "INPUT";
          }
        }
        const rawIdx = STAGE_STEP_INDEX[failedStage] ?? 0;
        const failedIdx = Math.max(
          0,
          Math.min(this.steps.length - 1, rawIdx),
        );
        if (stepIndex < failedIdx) return "completed";
        if (stepIndex === failedIdx) return "error";
        return "pending";
      }
      if (stage === "EXPORTED") {
        return "completed";
      }
      const currentIdx = STAGE_STEP_INDEX[stage] ?? 0;
      if (stepIndex < currentIdx) return "completed";
      if (stepIndex === currentIdx) {
        if (stage === "AWAITING_OUTLINE_APPROVAL") return "paused";
        return "active";
      }
      return "pending";
    },

    get pdfIframeSrc() {
      if (!this.activeProjectId || !this.exports.pdf) return "";
      return finecoApiUrl(
        `/api/projects/${this.activeProjectId}/export/pdf?v=${this.pdfCacheBust}`,
      );
    },

    // -----------------------------------------------------------------
    // Dynamic Gemini Model Discovery & Runtime Settings
    // -----------------------------------------------------------------

    get modelSelectOptions() {
      const seen = new Set();
      const options = [];
      const append = (name) => {
        const cleaned = String(name || "").trim();
        if (cleaned && !seen.has(cleaned)) {
          seen.add(cleaned);
          options.push(cleaned);
        }
      };
      // When the API returns verified usable models, show ONLY those supported models
      // (never re-inject stale/unsupported models like gemini-4-neon into dropdowns).
      if (Array.isArray(this.availableModels) && this.availableModels.length > 0) {
        for (const m of this.availableModels) {
          append(m);
        }
        return options;
      }
      append(this.modelConfig.model_data_code);
      append(this.modelConfig.model_smart);
      append(this.modelConfig.model_fast);
      for (const fb of this.modelConfig.model_fallbacks || []) {
        append(fb);
      }
      append(this.modelDraft.model_data_code);
      append(this.modelDraft.model_smart);
      append(this.modelDraft.model_fast);
      for (const fb of this.modelDraft.model_fallbacks || []) {
        append(fb);
      }
      return options;
    },

    sanitizeModelSelectionToUsable() {
      if (!Array.isArray(this.availableModels) || this.availableModels.length === 0) {
        return;
      }
      const usableSet = new Set(this.availableModels);
      const preferred =
        this.availableModels.find((m) => m === "gemini-2.5-flash") ||
        this.availableModels[0];

      if (!usableSet.has(this.modelDraft.model_data_code)) {
        this.modelDraft.model_data_code = preferred;
      }
      if (!usableSet.has(this.modelDraft.model_smart)) {
        this.modelDraft.model_smart = preferred;
      }
      if (!usableSet.has(this.modelDraft.model_fast)) {
        this.modelDraft.model_fast = preferred;
      }
      this.modelDraft.model_fallbacks = (
        this.modelDraft.model_fallbacks || []
      ).filter((m) => usableSet.has(m));
    },

    get availableFallbackAdditions() {
      const active = new Set(this.modelDraft.model_fallbacks || []);
      return this.modelSelectOptions.filter((m) => !active.has(m));
    },

    prettifyModelName(modelId) {
      const raw = String(modelId || "").trim();
      if (!raw) return "";
      let slug = raw.includes("/") ? raw.split("/").pop() : raw;
      let tagSuffix = "";
      if (slug.includes(":")) {
        const [base, tag] = slug.split(":", 2);
        slug = base;
        if (tag && tag.trim()) {
          tagSuffix = ` (${tag.trim()[0].toUpperCase()}${tag.trim().slice(1)})`;
        }
      }
      const upperTokens = new Set(["gpt", "ai", "vl", "r1", "v2", "v3", "v4", "oss"]);
      const normalized = slug.replace(/flash[-_]lite/gi, "Flash-Lite");
      const parts = normalized.split(/[-_]+/).filter(Boolean);
      const formatted = parts.map((part) => {
        const low = part.toLowerCase();
        if (part === "Flash-Lite") return "Flash-Lite";
        if (low === "deepseek") return "DeepSeek";
        if (low === "gpt") return "GPT";
        if (low === "4o") return "4o";
        if (upperTokens.has(low)) return low.toUpperCase();
        if (/^\d+(?:\.\d+)?b$/.test(low)) return low.toUpperCase();
        if (/^\d+(?:\.\d+)*$/.test(low)) return part;
        return part[0].toUpperCase() + part.slice(1);
      });
      return (
        formatted
          .join(" ")
          .replace(/\bGPT (\d)/g, "GPT-$1")
          .replace(/\bFlash Lite\b/g, "Flash-Lite") + tagSuffix
      );
    },

    buildFallbackModelMeta(modelId, source = "gemini") {
      const id = String(modelId || "").trim();
      const low = id.toLowerCase();
      const displayName = this.prettifyModelName(id) || id;
      const paramMatch = id.match(/(?:^|[-_/])(\d+(?:\.\d+)?)[bB](?:$|[-_/:])/);
      const paramSize = paramMatch ? `${paramMatch[1].toUpperCase()}B` : "";

      if (source === "gemini" || low.startsWith("gemini")) {
        let tierBadge = "General · Gemini";
        let description =
          "General-purpose model available via configured API endpoint.";
        let contextBadge = low.includes("hydrogen") ? "2M ctx" : "1M ctx";
        if (low.includes("lite") || low.includes("8b")) {
          tierBadge = "Ultra-Fast · Lightweight";
          description =
            "Low-latency model suited for fast verification, citation checks, and local execution.";
        } else if (
          low.includes("pro") ||
          low.includes("hydrogen") ||
          low.includes("ultra") ||
          low.includes("thinking")
        ) {
          tierBadge = "Deep Reasoning · Pro";
          description =
            "High-capacity reasoning and large context window for complex outlining and synthesis.";
        } else if (low.includes("flash")) {
          tierBadge = "Balanced · High Quota";
          description =
            "Fast throughput and strong table parsing, ideal for PDF extraction and Python quant scripts.";
        }
        if ((low.includes("preview") || low.includes("exp")) && !tierBadge.includes("Preview")) {
          tierBadge = `${tierBadge} · Preview`;
        }
        return {
          id,
          name: id,
          display_name: displayName,
          provider: "Google Gemini",
          tier_badge: tierBadge,
          context_badge: contextBadge,
          description,
          param_size: paramSize,
        };
      }

      // 9Router / OpenAI-compatible fallback metadata
      let provider = "9Router";
      if (low.includes("nousresearch") || low.includes("hermes")) provider = "NousResearch";
      else if (low.includes("groq")) provider = "Groq";
      else if (low.includes("openrouter")) provider = "OpenRouter";
      else if (low.includes("anthropic") || low.includes("claude")) provider = "Anthropic";
      else if (low.includes("openai") || low.includes("gpt-")) provider = "OpenAI";
      else if (low.includes("meta") || low.includes("llama")) provider = "Meta Llama";
      else if (low.includes("qwen")) provider = "Qwen";
      else if (low.includes("deepseek")) provider = "DeepSeek";
      else if (low.includes("mistral")) provider = "Mistral AI";

      let contextBadge = "";
      if (low.includes("claude")) contextBadge = "200K ctx";
      else if (
        low.includes("hermes") ||
        low.includes("llama-3") ||
        low.includes("qwen") ||
        low.includes("gpt-4") ||
        low.includes("deepseek")
      ) {
        contextBadge = "128K ctx";
      }

      const isLight =
        low.includes("flash-lite") ||
        low.includes("lite") ||
        low.includes("8b") ||
        low.includes("7b") ||
        low.includes("3b") ||
        low.includes("mini") ||
        low.includes("nano") ||
        low.includes("haiku");
      const isProseDebate =
        low.includes("hermes") ||
        low.includes("70b") ||
        low.includes("405b") ||
        low.includes("72b") ||
        low.includes("123b") ||
        low.includes("sonnet") ||
        low.includes("opus");
      const isDeepReasoning =
        low.includes("pro") ||
        low.includes("hydrogen") ||
        low.includes("reason") ||
        low.includes("r1") ||
        low.includes("o1") ||
        low.includes("o3");
      const isFlash = low.includes("flash") && !isLight;

      let tierBadge = paramSize ? `${paramSize} · General` : "General";
      let description =
        "General-purpose model available via configured API endpoint.";
      if (isLight) {
        tierBadge = "Ultra-Fast · Lightweight";
        description =
          "Low-latency model suited for fast verification, citation checks, and local execution.";
      } else if (isProseDebate) {
        tierBadge = "Prose & Debate";
        description =
          "Instruction-tuned prose engine for natural academic writing and dialectical counter-arguments.";
      } else if (isDeepReasoning) {
        tierBadge = "Deep Reasoning · Pro";
        description =
          "High-capacity reasoning and large context window for complex outlining and synthesis.";
      } else if (isFlash) {
        tierBadge = "Balanced · High Quota";
        description =
          "Fast throughput and strong table parsing, ideal for PDF extraction and Python quant scripts.";
      }

      return {
        id,
        name: id,
        display_name: displayName,
        provider,
        tier_badge: tierBadge,
        context_badge: contextBadge,
        description,
        param_size: paramSize,
      };
    },

    getGeminiModelMeta(modelId) {
      const id = String(modelId || "").trim();
      if (!id) {
        return {
          id: "",
          display_name: "Select Gemini model...",
          provider: "Google Gemini",
          tier_badge: "",
          context_badge: "",
          description: "",
        };
      }
      const found = (this.modelDetails || []).find(
        (item) => (item?.id || item?.name) === id,
      );
      if (found && found.display_name && found.description) {
        return found;
      }
      return this.buildFallbackModelMeta(id, "gemini");
    },

    get9RouterModelMeta(modelId) {
      const id = String(modelId || "").trim();
      if (!id) {
        return {
          id: "",
          display_name: "Select or enter Model ID...",
          provider: "9Router",
          tier_badge: "",
          context_badge: "",
          description: "",
        };
      }
      const found = (this.nineRouterModelDetails || []).find(
        (item) => (item?.id || item?.name) === id,
      );
      if (found && found.display_name && found.description) {
        return found;
      }
      return this.buildFallbackModelMeta(id, "9router");
    },

    get geminiModelOptionItems() {
      return this.modelSelectOptions.map((id) => this.getGeminiModelMeta(id));
    },

    get availableFallbackOptionItems() {
      return this.availableFallbackAdditions.map((id) =>
        this.getGeminiModelMeta(id),
      );
    },

    get nineRouterOptionItems() {
      if (
        Array.isArray(this.nineRouterModelDetails) &&
        this.nineRouterModelDetails.length > 0
      ) {
        return this.nineRouterModelDetails;
      }
      if (
        Array.isArray(this.nineRouterModels) &&
        this.nineRouterModels.length > 0
      ) {
        return this.nineRouterModels.map((id) => this.get9RouterModelMeta(id));
      }
      return [
        "nousresearch/hermes-3-llama-3.1-70b",
        "nousresearch/hermes-3-llama-3.1-8b",
        "nousresearch/hermes-4-70b",
      ].map((id) => this.get9RouterModelMeta(id));
    },

    get filteredNineRouterModelItems() {
      const q = String(this.nineRouterSearch || "").trim().toLowerCase();
      const items = this.nineRouterOptionItems;
      if (!q) return items;
      return items.filter((item) => {
        const hay = [
          item.id,
          item.display_name,
          item.provider,
          item.tier_badge,
          item.context_badge,
          item.description,
        ]
          .filter(Boolean)
          .join(" ")
          .toLowerCase();
        return hay.includes(q);
      });
    },

    open9RouterDropdown() {
      if (this.openDropdown === "popover_9router") {
        this.closeDropdown("popover_9router");
        return;
      }
      this.openDropdown = "popover_9router";
      this.$nextTick(() => {
        const menu = document.getElementById("popover-9router-menu");
        if (menu && typeof menu.scrollIntoView === "function") {
          menu.scrollIntoView({ block: "nearest", behavior: "smooth" });
        }
        const inp = document.getElementById("nine-router-search-input");
        if (inp) inp.focus({ preventScroll: true });
      });
    },

    select9RouterModel(modelId) {
      const clean = String(modelId || "").trim();
      if (!clean) return;
      this.modelDraft.hermes_prose_model = clean;
      this.modelDraft.use_9router_for_prose = true;
      this.nineRouterSearch = "";
      this.closeDropdown("popover_9router");
    },

    get hasUnsavedModelChanges() {
      if (this.modelDraft.model_fast !== this.modelConfig.model_fast) {
        return true;
      }
      if (this.modelDraft.model_smart !== this.modelConfig.model_smart) {
        return true;
      }
      if (
        this.modelDraft.model_data_code !== this.modelConfig.model_data_code
      ) {
        return true;
      }
      if (
        this.modelDraft.model_prose_writer !==
        this.modelConfig.model_prose_writer
      ) {
        return true;
      }
      if (
        this.modelDraft.prose_writer_base_url !==
        this.modelConfig.prose_writer_base_url
      ) {
        return true;
      }
      if (String(this.modelDraft.prose_writer_api_key || "").trim()) {
        return true;
      }
      if (
        this.modelDraft.nine_router_base_url !==
        this.modelConfig.nine_router_base_url
      ) {
        return true;
      }
      if (
        this.modelDraft.nine_router_api_key !==
        this.modelConfig.nine_router_api_key
      ) {
        return true;
      }
      if (
        this.modelDraft.hermes_prose_model !==
        this.modelConfig.hermes_prose_model
      ) {
        return true;
      }
      if (
        Boolean(this.modelDraft.use_9router_for_prose) !==
        Boolean(this.modelConfig.use_9router_for_prose)
      ) {
        return true;
      }
      const a = this.modelDraft.model_fallbacks || [];
      const b = this.modelConfig.model_fallbacks || [];
      if (a.length !== b.length) return true;
      return a.some((val, i) => val !== b[i]);
    },

    syncModelDraftFromConfig() {
      this.modelDraft = {
        model_fast: this.modelConfig.model_fast,
        model_smart: this.modelConfig.model_smart,
        model_fallbacks: [...(this.modelConfig.model_fallbacks || [])],
        model_data_code:
          this.modelConfig.model_data_code || this.modelConfig.model_fast,
        model_prose_writer:
          this.modelConfig.model_prose_writer || this.modelConfig.model_smart,
        prose_writer_base_url: this.modelConfig.prose_writer_base_url || "",
        prose_writer_api_key: "",
        nine_router_base_url:
          this.modelConfig.nine_router_base_url || "http://localhost:20128/v1",
        nine_router_api_key: this.modelConfig.nine_router_api_key || "9router",
        hermes_prose_model:
          this.modelConfig.hermes_prose_model ||
          "nousresearch/hermes-3-llama-3.1-70b",
        use_9router_for_prose: Boolean(this.modelConfig.use_9router_for_prose),
      };
      this.fallbackToAdd = "";
      this.sanitizeModelSelectionToUsable();
    },

    applyProseWriterPreset(modelName, baseUrl) {
      this.modelDraft.model_prose_writer = modelName;
      if (baseUrl) {
        this.modelDraft.prose_writer_base_url = baseUrl;
      }
    },

    toggleModelPopover() {
      if (this.showApiKeyModal) {
        this.showApiKeyModal = false;
      } else {
        this.openModelSettingsModal();
      }
    },

    async loadAvailableModels(forceRefresh = false) {
      this.isLoadingModels = true;
      try {
        const url = forceRefresh ? "/api/models?refresh=true" : "/api/models";
        const res = await fetch(url);
        if (!res.ok) {
          throw new Error(`Failed to fetch Gemini models (${res.status})`);
        }
        const data = await res.json();
        this.availableModels = Array.isArray(data.models) ? data.models : [];
        this.excludedModels = Array.isArray(data.excluded_models)
          ? data.excluded_models
          : [];
        this.modelsVerifiedUsable = Boolean(data.verified_usable);
        this.modelDetails = Array.isArray(data.model_details)
          ? data.model_details
          : [];
        this.modelsCached = Boolean(data.cached);
        this.modelsError = data.error || "";

        const wasDirty = this.showApiKeyModal && this.hasUnsavedModelChanges;
        this.modelConfig = {
          model_fast: data.model_fast || this.modelConfig.model_fast,
          model_smart: data.model_smart || this.modelConfig.model_smart,
          model_fallbacks: Array.isArray(data.model_fallbacks)
            ? [...data.model_fallbacks]
            : [...(this.modelConfig.model_fallbacks || [])],
          model_data_code:
            data.model_data_code ||
            data.model_fast ||
            this.modelConfig.model_data_code,
          model_prose_writer:
            data.model_prose_writer ||
            data.model_smart ||
            this.modelConfig.model_prose_writer,
          prose_writer_base_url:
            data.prose_writer_base_url !== undefined
              ? data.prose_writer_base_url
              : this.modelConfig.prose_writer_base_url,
          prose_writer_api_key_configured: Boolean(
            data.prose_writer_api_key_configured,
          ),
          prose_writer_active_provider:
            data.prose_writer_active_provider ||
            this.modelConfig.prose_writer_active_provider,
          nine_router_base_url:
            data.nine_router_base_url || this.modelConfig.nine_router_base_url,
          nine_router_api_key:
            data.nine_router_api_key || this.modelConfig.nine_router_api_key,
          hermes_prose_model:
            data.hermes_prose_model || this.modelConfig.hermes_prose_model,
          use_9router_for_prose:
            data.use_9router_for_prose !== undefined
              ? Boolean(data.use_9router_for_prose)
              : this.modelConfig.use_9router_for_prose,
        };
        if (!wasDirty) {
          this.syncModelDraftFromConfig();
        } else {
          this.sanitizeModelSelectionToUsable();
        }
        if (forceRefresh && !this.modelsError) {
          this.showToast(
            `Found ${this.availableModels.length} usable Gemini model(s).`,
            "success",
            2800,
          );
        }
      } catch (err) {
        console.warn("Unable to load Gemini models:", err);
        this.modelsError = err.message || "Unable to load models from API.";
        if (forceRefresh) {
          this.showToast(this.modelsError, "error", 4500);
        }
      } finally {
        this.isLoadingModels = false;
      }
    },

    addFallbackModel(modelName = this.fallbackToAdd) {
      const cleaned = String(modelName || "").trim();
      if (!cleaned) return;
      if (!Array.isArray(this.modelDraft.model_fallbacks)) {
        this.modelDraft.model_fallbacks = [];
      }
      if (!this.modelDraft.model_fallbacks.includes(cleaned)) {
        this.modelDraft.model_fallbacks.push(cleaned);
      }
      this.fallbackToAdd = "";
      this.sanitizeModelSelectionToUsable();
    },

    removeFallbackModel(idx) {
      if (!Array.isArray(this.modelDraft.model_fallbacks)) return;
      this.modelDraft.model_fallbacks.splice(idx, 1);
    },

    moveFallbackModel(idx, delta) {
      const list = this.modelDraft.model_fallbacks;
      if (!Array.isArray(list)) return;
      const target = idx + delta;
      if (target < 0 || target >= list.length) return;
      const tmp = list[idx];
      list[idx] = list[target];
      list[target] = tmp;
    },

    resetModelDraft() {
      this.syncModelDraftFromConfig();
      this.apiKeyForm.gemini_api_keys = "";
      this.apiKeyForm.openai_compat_api_key = "";
    },

    async saveModelSettings() {
      if (this.isSavingModels) return;
      const payload = {
        model_fast: String(this.modelDraft.model_fast || "").trim(),
        model_smart: String(this.modelDraft.model_smart || "").trim(),
        model_data_code: String(
          this.modelDraft.model_data_code || this.modelDraft.model_fast || "",
        ).trim(),
        model_prose_writer: String(
          this.modelDraft.model_prose_writer || "",
        ).trim(),
        prose_writer_base_url: String(
          this.modelDraft.prose_writer_base_url || "",
        ).trim(),
        nine_router_base_url: String(
          this.modelDraft.nine_router_base_url || "",
        ).trim(),
        nine_router_api_key: String(
          this.modelDraft.nine_router_api_key || "",
        ).trim(),
        hermes_prose_model: String(
          this.modelDraft.hermes_prose_model || "",
        ).trim(),
        use_9router_for_prose: Boolean(this.modelDraft.use_9router_for_prose),
        model_fallbacks: (this.modelDraft.model_fallbacks || [])
          .map((m) => String(m || "").trim())
          .filter(Boolean),
      };
      const proseKey = String(this.modelDraft.prose_writer_api_key || "").trim();
      if (proseKey) {
        payload.prose_writer_api_key = proseKey;
      }
      if (!payload.model_fast || !payload.model_smart || !payload.model_data_code) {
        this.showToast("Data/Code, Smart, and Fast models cannot be empty.", "warning");
        return;
      }

      this.isSavingModels = true;
      try {
        const res = await fetch("/api/settings/models", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Failed to save model settings.");
        }
        const updated = await res.json();
        this.modelConfig = {
          model_fast: updated.model_fast,
          model_smart: updated.model_smart,
          model_fallbacks: Array.isArray(updated.model_fallbacks)
            ? [...updated.model_fallbacks]
            : [],
          model_data_code: updated.model_data_code || updated.model_fast,
          model_prose_writer: updated.model_prose_writer || updated.model_smart,
          prose_writer_base_url: updated.prose_writer_base_url || "",
          prose_writer_api_key_configured: Boolean(
            updated.prose_writer_api_key_configured,
          ),
          prose_writer_active_provider:
            updated.prose_writer_active_provider || "gemini",
          nine_router_base_url:
            updated.nine_router_base_url ||
            this.modelConfig.nine_router_base_url,
          nine_router_api_key:
            updated.nine_router_api_key || this.modelConfig.nine_router_api_key,
          hermes_prose_model:
            updated.hermes_prose_model || this.modelConfig.hermes_prose_model,
          use_9router_for_prose:
            updated.use_9router_for_prose !== undefined
              ? Boolean(updated.use_9router_for_prose)
              : this.modelConfig.use_9router_for_prose,
        };
        this.apiKeyStatus = Object.assign({}, this.apiKeyStatus, {
          nine_router_base_url: this.modelConfig.nine_router_base_url,
          nine_router_api_key: this.modelConfig.nine_router_api_key,
          hermes_prose_model: this.modelConfig.hermes_prose_model,
          use_9router_for_prose: this.modelConfig.use_9router_for_prose,
        });
        this.syncModelDraftFromConfig();
        this.showModelPopover = false;
        const routeSummary = this.modelConfig.use_9router_for_prose
          ? `Hermes (${this.modelConfig.hermes_prose_model}) · Gemini (${this.modelConfig.model_data_code})`
          : `Gemini (${this.modelConfig.model_data_code})`;
        this.showToast(
          `Saved routing: ${routeSummary}.`,
          "success",
          3600,
        );
      } catch (err) {
        console.error(err);
        this.showToast(err.message || "Could not save model settings.", "error");
      } finally {
        this.isSavingModels = false;
      }
    },

    exportUrl(fmt, download = true) {
      if (!this.activeProjectId) return "#";
      const qs = fmt === "pdf" && download ? "?download=1" : "";
      return finecoApiUrl(
        `/api/projects/${this.activeProjectId}/export/${fmt}${qs}`,
      );
    },

    get hasProjectContent() {
      if (!this.activeProject) return false;
      if (this.exports?.md) return true;
      return (this.drafts || []).some(
        (d) => String(d?.content_md || "").trim().length > 0,
      );
    },

    get isPdfCompiling() {
      return Boolean(
        this.activeProject?.stage === "EXPORTING" ||
          this.splitEditor?.isSaving ||
          this.isRefreshingPdf,
      );
    },

    applyPreviewManifest(manifest, projectId = this.activeProjectId) {
      const normalized = {
        project_id: String(projectId || manifest?.project_id || ""),
        page_count: Number(manifest?.page_count || (Array.isArray(manifest?.pages) ? manifest.pages.length : 0)),
        version: String(manifest?.version || ""),
        pages: Array.isArray(manifest?.pages)
          ? manifest.pages.map((p) => finecoApiUrl(p))
          : [],
        pdf_url: finecoApiUrl(String(manifest?.pdf_url || "")),
        compile_ms: Number(manifest?.compile_ms || 0),
      };
      this.previewManifest = normalized;
      if (normalized.pdf_url) {
        this.splitEditor.pdfUrl = normalized.pdf_url;
      }
      window.dispatchEvent(
        new CustomEvent("fineco-preview-updated", { detail: normalized }),
      );
    },

    async fetchPreviewManifest(
      projectId = this.activeProjectId,
      { forceRefresh = false } = {},
    ) {
      if (!projectId) return null;
      try {
        const qs = forceRefresh ? "?refresh=true" : "";
        const res = await fetch(
          `/api/projects/${encodeURIComponent(projectId)}/preview/manifest${qs}`,
          { cache: "no-store" },
        );
        if (!res.ok) return null;
        const data = await res.json();
        this.applyPreviewManifest(data, projectId);
        return data;
      } catch (err) {
        console.warn("Unable to load Typst SVG preview manifest:", err);
        return null;
      }
    },

    async refreshPreview() {
      if (!this.activeProjectId || (!this.exports.pdf && !this.exports.typ)) {
        return;
      }
      this.isRefreshingPdf = true;
      this.pdfCacheBust = Date.now();
      try {
        await this.fetchPreviewManifest(this.activeProjectId, {
          forceRefresh: true,
        });
      } finally {
        setTimeout(() => {
          this.isRefreshingPdf = false;
        }, 250);
      }
    },

    // -----------------------------------------------------------------
    // Resizable 3-Column Split Panes (localStorage + proportional default)
    // -----------------------------------------------------------------

    getRemainingWidthForCenterRight(leftPx = this.paneWidths.left) {
      const root = document.getElementById("workspace-split-root");
      const totalWidth = root?.clientWidth || window.innerWidth || 1440;
      const handlesWidth = this.sidebarCollapsed ? 4 : 8;
      const usedLeft = this.sidebarCollapsed ? 0 : leftPx;
      return Math.max(
        PANE_LIMITS.centerMin + PANE_LIMITS.rightMin,
        totalWidth - usedLeft - handlesWidth,
      );
    },

    computeCenterFromRatio(leftPx, ratio = DEFAULT_CENTER_RATIO) {
      const remaining = this.getRemainingWidthForCenterRight(leftPx);
      return Math.round(remaining * ratio);
    },

    clampPaneWidths(leftRaw, centerRaw) {
      const root = document.getElementById("workspace-split-root");
      const totalWidth = root?.clientWidth || window.innerWidth || 1440;
      const handlesWidth = this.sidebarCollapsed ? 4 : 8;

      let left = Math.round(
        Math.max(
          PANE_LIMITS.leftMin,
          Math.min(PANE_LIMITS.leftMax, Number(leftRaw) || DEFAULT_LEFT_WIDTH),
        ),
      );
      const fallbackCenter = this.computeCenterFromRatio(
        left,
        this.paneCenterRatio || DEFAULT_CENTER_RATIO,
      );
      let center = Math.round(
        Math.max(
          PANE_LIMITS.centerMin,
          Math.min(PANE_LIMITS.centerMax, Number(centerRaw) || fallbackCenter),
        ),
      );

      const usedLeft = this.sidebarCollapsed ? 0 : left;
      const maxCenterForViewport = Math.max(
        PANE_LIMITS.centerMin,
        Math.min(
          PANE_LIMITS.centerMax,
          totalWidth - usedLeft - PANE_LIMITS.rightMin - handlesWidth,
        ),
      );
      center = Math.min(center, maxCenterForViewport);

      if (!this.sidebarCollapsed) {
        const maxLeftForViewport = Math.max(
          PANE_LIMITS.leftMin,
          Math.min(
            PANE_LIMITS.leftMax,
            totalWidth - center - PANE_LIMITS.rightMin - handlesWidth,
          ),
        );
        left = Math.min(left, maxLeftForViewport);
      }

      return { left, center };
    },

    toggleSidebarCollapsed() {
      this.sidebarCollapsed = !this.sidebarCollapsed;
      if (this.isDesktop) {
        this.$nextTick(() => {
          const nextCenter = this.computeCenterFromRatio(
            this.paneWidths.left,
            this.paneCenterRatio || DEFAULT_CENTER_RATIO,
          );
          this.paneWidths = this.clampPaneWidths(
            this.paneWidths.left,
            nextCenter,
          );
        });
      }
    },

    initSplitPanes() {
      this.isDesktop = window.innerWidth >= 1024;
      try {
        const raw = window.localStorage.getItem(PANE_STORAGE_KEY);
        if (raw) {
          const parsed = JSON.parse(raw);
          const savedLeft = Number(parsed.left) || DEFAULT_LEFT_WIDTH;
          const savedRatio =
            typeof parsed.centerRatio === "number" &&
            parsed.centerRatio >= 0.2 &&
            parsed.centerRatio <= 0.7
              ? parsed.centerRatio
              : null;
          if (savedRatio !== null) {
            this.paneCenterRatio = savedRatio;
          }
          const initialCenter =
            savedRatio !== null
              ? this.computeCenterFromRatio(savedLeft, savedRatio)
              : Number(parsed.center) ||
                this.computeCenterFromRatio(savedLeft, DEFAULT_CENTER_RATIO);
          this.paneWidths = this.clampPaneWidths(savedLeft, initialCenter);
        } else {
          this.paneCenterRatio = DEFAULT_CENTER_RATIO;
          const defaultCenter = this.computeCenterFromRatio(
            DEFAULT_LEFT_WIDTH,
            DEFAULT_CENTER_RATIO,
          );
          this.paneWidths = this.clampPaneWidths(
            DEFAULT_LEFT_WIDTH,
            defaultCenter,
          );
        }
      } catch {
        this.paneCenterRatio = DEFAULT_CENTER_RATIO;
        this.paneWidths = this.clampPaneWidths(
          DEFAULT_LEFT_WIDTH,
          this.computeCenterFromRatio(DEFAULT_LEFT_WIDTH, DEFAULT_CENTER_RATIO),
        );
      }

      window.addEventListener("resize", () => {
        this.isDesktop = window.innerWidth >= 1024;
        if (this.isDesktop) {
          const targetCenter = this.computeCenterFromRatio(
            this.paneWidths.left,
            this.paneCenterRatio || DEFAULT_CENTER_RATIO,
          );
          this.paneWidths = this.clampPaneWidths(
            this.paneWidths.left,
            targetCenter,
          );
        }
      });
    },

    persistPaneWidths() {
      try {
        const remaining = this.getRemainingWidthForCenterRight(
          this.paneWidths.left,
        );
        if (remaining > 0) {
          this.paneCenterRatio = Math.max(
            0.22,
            Math.min(0.68, this.paneWidths.center / remaining),
          );
        }
        window.localStorage.setItem(
          PANE_STORAGE_KEY,
          JSON.stringify({
            left: this.paneWidths.left,
            center: this.paneWidths.center,
            centerRatio: Math.round(this.paneCenterRatio * 1000) / 1000,
          }),
        );
      } catch {
        // Ignore storage quota errors
      }
    },

    resetPaneWidths() {
      this.paneCenterRatio = DEFAULT_CENTER_RATIO;
      const defaultCenter = this.computeCenterFromRatio(
        DEFAULT_LEFT_WIDTH,
        DEFAULT_CENTER_RATIO,
      );
      this.paneWidths = this.clampPaneWidths(
        DEFAULT_LEFT_WIDTH,
        defaultCenter,
      );
      this.persistPaneWidths();
    },

    startPaneResize(which, event) {
      if (!this.isDesktop) return;
      if (this._resizeCleanup) {
        this._resizeCleanup();
      }

      const startX = event.clientX;
      const startLeft = this.paneWidths.left;
      const startCenter = this.paneWidths.center;

      this.resizingPane = which;
      document.body.classList.add("is-resizing-panes");

      const onMouseMove = (moveEvt) => {
        const dx = moveEvt.clientX - startX;
        if (which === "left") {
          const next = this.clampPaneWidths(startLeft + dx, startCenter);
          this.paneWidths = { ...this.paneWidths, left: next.left };
        } else if (which === "center") {
          const next = this.clampPaneWidths(startLeft, startCenter + dx);
          this.paneWidths = { ...this.paneWidths, center: next.center };
        }
      };

      const cleanup = () => {
        window.removeEventListener("mousemove", onMouseMove);
        window.removeEventListener("mouseup", cleanup);
        window.removeEventListener("blur", cleanup);
        document.body.classList.remove("is-resizing-panes");
        this.resizingPane = null;
        this._resizeCleanup = null;
        this.persistPaneWidths();
      };

      this._resizeCleanup = cleanup;
      window.addEventListener("mousemove", onMouseMove);
      window.addEventListener("mouseup", cleanup);
      window.addEventListener("blur", cleanup);
    },

    // -----------------------------------------------------------------
    // Editorial Header, Source Metadata & Profile Spec Card Helpers
    // -----------------------------------------------------------------

    get headerModelAssignment() {
      const use9Router =
        Boolean(this.modelConfig.use_9router_for_prose) &&
        this.modelConfig.prose_writer_active_provider === "9router";
      const isOpenAiCompat =
        !use9Router &&
        this.modelConfig.prose_writer_active_provider === "openai_compat" &&
        Boolean(this.modelConfig.model_prose_writer);

      const proseId = use9Router
        ? this.modelConfig.hermes_prose_model ||
          "nousresearch/hermes-3-llama-3.1-70b"
        : isOpenAiCompat
          ? this.modelConfig.model_prose_writer
          : this.modelConfig.model_prose_writer ||
            this.modelConfig.model_smart ||
            "gemini-2.5-flash";
      const proseMeta = use9Router || isOpenAiCompat
        ? this.get9RouterModelMeta(proseId)
        : this.getGeminiModelMeta(proseId);
      const proseVia = use9Router
        ? "via 9Router"
        : isOpenAiCompat
          ? "OpenAI-compat"
          : "Fallback Gemini";

      const dataId =
        this.modelConfig.model_data_code ||
        this.modelConfig.model_fast ||
        "gemini-2.5-flash";
      const dataMeta = this.getGeminiModelMeta(dataId);

      const smartId = this.modelConfig.model_smart || "gemini-2.5-flash";
      const smartMeta = this.getGeminiModelMeta(smartId);

      const fastId = this.modelConfig.model_fast || "gemini-2.5-flash";
      const fastMeta = this.getGeminiModelMeta(fastId);

      return {
        prose: {
          id: proseId,
          displayName: proseMeta.display_name || proseId,
          via: proseVia,
          is9Router: use9Router,
        },
        dataQuant: {
          id: dataId,
          displayName: dataMeta.display_name || dataId,
        },
        smart: {
          id: smartId,
          displayName: smartMeta.display_name || smartId,
        },
        fast: {
          id: fastId,
          displayName: fastMeta.display_name || fastId,
        },
        tooltipTitle: this.apiKeyStatus.configured
          ? `Prose Writer: ${proseMeta.display_name} (${proseId}, ${proseVia}) | Data & Quant: ${dataMeta.display_name} (${dataId}) | Fallback / Fast: ${smartMeta.display_name} / ${fastMeta.display_name}`
          : "API keys not configured · Click to set up models & keys",
      };
    },

    get primaryHeaderModelName() {
      if (
        this.modelConfig.use_9router_for_prose &&
        this.modelConfig.prose_writer_active_provider === "9router"
      ) {
        return "Hermes · Gemini";
      }
      if (
        this.modelConfig.prose_writer_active_provider === "openai_compat" &&
        this.modelConfig.model_prose_writer
      ) {
        const raw = this.modelConfig.model_prose_writer;
        return raw.includes("/") ? raw.split("/").pop() : raw;
      }
      return (
        this.modelConfig.model_data_code ||
        this.modelConfig.model_smart ||
        "gemini-2.5-flash"
      );
    },

    get apiKeyBadgeText() {
      if (!this.apiKeyStatus.configured) return "Setup";
      const total =
        (Number(this.apiKeyStatus.gemini_key_count) ||
          (this.apiKeyStatus.gemini_configured ? 1 : 0)) +
        (this.apiKeyStatus.openai_compat_configured ? 1 : 0);
      if (total > 1) return `${total} keys`;
      if (total === 1) return "1 key";
      return "Ready";
    },

    get headerStageInfo() {
      const stage = this.activeProject?.stage || "INPUT";
      const total = this.steps.length;
      if (!this.activeProject) {
        return {
          stepNum: 0,
          total,
          label: "No Project",
          state: "pending",
          text: "No Project",
        };
      }
      if (stage === "EXPORTED") {
        return {
          stepNum: 6,
          total,
          label: "Export",
          state: "completed",
          text: `Stage 6/${total} · Export`,
        };
      }
      if (stage === "FAILED") {
        let failedIdx = this.steps.findIndex((_, idx) => this.getStepState(idx) === "error");
        if (failedIdx < 0) failedIdx = 0;
        const step = this.steps[failedIdx];
        return {
          stepNum: step.num,
          total,
          label: step.label,
          state: "error",
          text: `Stage ${step.num}/${total} · ${step.label}`,
        };
      }
      const idx = Math.max(0, Math.min(total - 1, STAGE_STEP_INDEX[stage] ?? 0));
      const step = this.steps[idx];
      const state = this.getStepState(idx);
      return {
        stepNum: step.num,
        total,
        label: step.label,
        state,
        text: `Stage ${step.num}/${total} · ${step.label}`,
      };
    },

    get primaryPipelineAction() {
      const stage = this.activeProject?.stage || "INPUT";
      if (this.isRunning) {
        return {
          label: "Running",
          mode: "running",
          title: `Running (${stage})`,
        };
      }
      if (stage === "AWAITING_OUTLINE_APPROVAL") {
        return {
          label: "Resume",
          mode: "review",
          title: "Approve the outline to continue",
        };
      }
      if (stage === "FAILED") {
        return {
          label: "Resume",
          mode: "resume",
          title: "Resume from the last checkpoint",
        };
      }
      if (stage === "EXPORTED") {
        return {
          label: "Rerun",
          mode: "rerun",
          title: "Rerun the full pipeline",
        };
      }
      return {
        label: "Run",
        mode: "run",
        title: "Run the research pipeline",
      };
    },

    handlePrimaryPipelineAction() {
      if (!this.activeProject || this.isRunning) return;
      const mode = this.primaryPipelineAction.mode;
      if (mode === "review") {
        this.activeTab = "outline";
        return;
      }
      if (mode === "resume") {
        this.resumePipeline();
        return;
      }
      if (mode === "rerun") {
        this.runPipeline(true);
        return;
      }
      this.runPipeline(false);
    },

    get recentSourceFiles() {
      const files = this.activeProject?.files || [];
      if (files.length <= 2) return [...files].reverse();
      return files.slice(-2).reverse();
    },

    openSourcesTab() {
      this.activeTab = "citations";
    },

    get profileStyleSummary() {
      const parts = [this.toneShortLabel];
      if (this.profile?.structural_preferences?.require_counter_arguments) {
        parts.push("Counter-Args");
      }
      return parts.join(" · ");
    },

    get profileRubricSummary() {
      const count = (this.profile?.rubric_criteria || []).length;
      if (count === 0) return "Not set";
      return `Active (${this.totalRubricWeight}%)`;
    },

    get profileRubricChipLabel() {
      const count = (this.profile?.rubric_criteria || []).length;
      if (count === 0) return "Rubric off";
      return `Rubric ${this.totalRubricWeight}%`;
    },

    formatFileMetaLine(file) {
      if (!file) return "";
      const sizeStr = this.formatBytes(file.size_bytes);
      const meta = this.sourceMetadata?.[file.filename];
      if (!meta) return sizeStr;
      const authorRaw = String(meta.authors || "").trim();
      const yearRaw = String(meta.year || "").trim();
      let shortAuthor = "";
      if (authorRaw) {
        const firstAuthor = authorRaw.split(/,|;| and | & /i)[0].trim();
        shortAuthor =
          firstAuthor.length > 22 ? `${firstAuthor.slice(0, 21)}…` : firstAuthor;
      }
      if (shortAuthor && yearRaw) {
        return `${shortAuthor}, ${yearRaw} · ${sizeStr}`;
      }
      if (shortAuthor) {
        return `${shortAuthor} · ${sizeStr}`;
      }
      if (meta.cite_key) {
        return `@${meta.cite_key} · ${sizeStr}`;
      }
      return sizeStr;
    },

    formatBytes(bytes) {
      const b = Number(bytes) || 0;
      if (b < 1024) return `${b} B`;
      if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
      return `${(b / (1024 * 1024)).toFixed(2)} MB`;
    },

    toggleSectionExpand(sectionId) {
      this.expandedSections[sectionId] = !this.expandedSections[sectionId];
    },

    toggleBibtexExpand(citeKey) {
      this.expandedBibtex[citeKey] = !this.expandedBibtex[citeKey];
    },

    rubricBadgeClass(score) {
      if (score === null || score === undefined) return "status-badge-neutral";
      const val = Number(score);
      if (val >= 85) return "status-badge-ok";
      if (val >= 70) return "status-badge-warn";
      return "status-badge-err";
    },

    rubricTextClass(score) {
      if (score === null || score === undefined) return "text-[#5d7491]";
      const val = Number(score);
      if (val >= 85) return "status-text-ok";
      if (val >= 70) return "status-text-warn";
      return "status-text-err";
    },

    rubricBarClass(score) {
      if (score === null || score === undefined) return "bg-[#5d7491]";
      const val = Number(score);
      if (val >= 85) return "status-bar-ok";
      if (val >= 70) return "status-bar-warn";
      return "status-bar-err";
    },

    projectStageBadgeClass(stage) {
      if (stage === "FAILED") return "status-badge-err";
      if (stage === "EXPORTED") return "status-badge-ok";
      if (stage === "AWAITING_OUTLINE_APPROVAL") return "status-badge-warn";
      return "status-badge-neutral";
    },

    // -----------------------------------------------------------------
    // Unified Custom Dropdown & Initial Prompt Card Helpers
    // -----------------------------------------------------------------

    toggleDropdown(name) {
      this.openDropdown = this.openDropdown === name ? null : name;
    },

    closeDropdown(name = null) {
      if (!name || this.openDropdown === name) {
        this.openDropdown = null;
      }
    },

    isDropdownOpen(name) {
      return this.openDropdown === name;
    },

    handleGlobalKeydown(event) {
      if (!this.splitEditor.open) return;
      const mod = event.ctrlKey || event.metaKey;
      const key = String(event.key || "").toLowerCase();

      if (mod && !event.altKey && key === "s") {
        event.preventDefault();
        this.saveSplitEditorSection();
        return;
      }

      // Never intercept Undo/Redo inside any input, textarea, or editable field.
      const target = event.target;
      const tag = String(target?.tagName || "").toLowerCase();
      if (
        tag === "textarea" ||
        tag === "input" ||
        target?.isContentEditable
      ) {
        return;
      }

      if (mod && !event.altKey && key === "z") {
        if (event.shiftKey && this.canSplitEditorRedo) {
          event.preventDefault();
          this.redoSplitEditor();
        } else if (!event.shiftKey && this.canSplitEditorUndo) {
          event.preventDefault();
          this.undoSplitEditor();
        }
      } else if (mod && !event.altKey && !event.shiftKey && key === "y") {
        if (this.canSplitEditorRedo) {
          event.preventDefault();
          this.redoSplitEditor();
        }
      }
    },

    handleGlobalEscape() {
      if (Object.values(this.expandedPreviewViewers || {}).some(Boolean)) {
        window.dispatchEvent(new CustomEvent("fineco-preview-collapse-all"));
        return;
      }
      if (this.splitEditor.open) {
        if (this.splitEditor.refineResult) {
          this.cancelRefinedSelection();
          return;
        }
        if (this.splitEditor.showCitationPopover) {
          this.splitEditor.showCitationPopover = false;
          return;
        }
        if (this.splitEditor.showImagePopover) {
          this.splitEditor.showImagePopover = false;
          return;
        }
        if (this.splitEditor.showTablePopover) {
          this.splitEditor.showTablePopover = false;
          return;
        }
        if (this.splitEditor.showSelectionMenu) {
          this.splitEditor.showSelectionMenu = false;
          return;
        }
        if (this.splitEditor.showVerifierIssues) {
          this.splitEditor.showVerifierIssues = false;
          return;
        }
        if (this.openDropdown) {
          this.openDropdown = null;
          return;
        }
        this.closeSplitEditor();
        return;
      }
      if (this.openDropdown) {
        this.openDropdown = null;
        return;
      }
      if (this.showOwnerPopover) {
        this.showOwnerPopover = false;
        return;
      }
      if (this.showStagePopover) {
        this.showStagePopover = false;
        return;
      }
      if (this.showExportMenu) {
        this.showExportMenu = false;
        return;
      }
      if (this.showModelPopover) {
        this.showModelPopover = false;
        return;
      }
      if (this.lightboxAsset) {
        this.lightboxAsset = null;
        return;
      }
      if (this.showSourceMetaModal) {
        this.showSourceMetaModal = false;
        return;
      }
      if (this.showNewProjectModal) {
        this.showNewProjectModal = false;
        return;
      }
      if (this.showApiKeyModal && this.apiKeyStatus.configured) {
        this.showApiKeyModal = false;
        return;
      }
      if (this.showProfileDrawer) {
        this.showProfileDrawer = false;
        return;
      }
      if (this.isEditingPrompt) {
        this.cancelEditingPrompt();
      }
    },

    projectShortTopic(proj) {
      if (!proj) return "";
      return String(proj.initial_prompt || proj.topic || "")
        .replace(/\s+/g, " ")
        .trim();
    },

    projectSecondaryMeta(proj) {
      if (!proj) return "";
      const shortPrompt = this.projectShortTopic(proj);
      const lang = String(proj.language || "vi").toUpperCase();
      const words = proj.target_word_count ?? "";
      return [shortPrompt, lang, words].filter(Boolean).join(" · ");
    },

    get activeProjectPrompt() {
      return String(
        this.activeProject?.initial_prompt || this.activeProject?.topic || "",
      ).trim();
    },

    get isPromptLong() {
      const txt = this.activeProjectPrompt;
      if (!txt) return false;
      const newlineCount = (txt.match(/\n/g) || []).length;
      return txt.length > 68 || newlineCount >= 2;
    },

    handlePromptStripClick() {
      if (!this.activeProject || this.isEditingPrompt) return;
      if (this.isPromptLong) {
        this.isPromptExpanded = !this.isPromptExpanded;
      } else {
        this.startEditingPrompt();
      }
    },

    startEditingPrompt() {
      if (!this.activeProject) return;
      this.promptEditBuffer = this.activeProjectPrompt;
      this.isEditingPrompt = true;
      this.isPromptExpanded = true;
    },

    cancelEditingPrompt() {
      this.isEditingPrompt = false;
      this.promptEditBuffer = "";
    },

    async saveEditedPrompt() {
      if (!this.activeProjectId || this.isSavingPrompt) return;
      const trimmed = String(this.promptEditBuffer || "").trim();
      if (!trimmed) {
        this.showToast("Research prompt cannot be empty.", "warning");
        return;
      }
      this.isSavingPrompt = true;
      try {
        const res = await fetch(`/api/projects/${this.activeProjectId}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            topic: trimmed,
            initial_prompt: trimmed,
          }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(err.detail || "Unable to update research prompt.");
        }
        const updated = await res.json();
        this.activeProject = updated;
        const idx = this.projects.findIndex((p) => p.id === updated.id);
        if (idx >= 0) {
          this.projects[idx] = updated;
        }
        this.isEditingPrompt = false;
        this.promptEditBuffer = "";
        this.showToast("Research prompt updated.", "success", 3000);
      } catch (err) {
        this.showToast(
          err.message || "Failed to update research prompt.",
          "error",
        );
      } finally {
        this.isSavingPrompt = false;
      }
    },

    async toggleStrictLocalOnly() {
      if (
        !this.activeProjectId ||
        !this.activeProject ||
        this.isUpdatingStrictLocal ||
        this.isRunning
      ) {
        return;
      }
      const nextVal = !Boolean(this.activeProject.strict_local_only);
      this.isUpdatingStrictLocal = true;
      try {
        const res = await fetch(`/api/projects/${this.activeProjectId}`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            strict_local_only: nextVal,
          }),
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({}));
          throw new Error(
            err.detail || "Unable to update Local Sources Only setting.",
          );
        }
        const updated = await res.json();
        this.activeProject = updated;
        const idx = this.projects.findIndex((p) => p.id === updated.id);
        if (idx >= 0) {
          this.projects[idx] = updated;
        }
        this.showToast(
          updated.strict_local_only
            ? "Local Sources Only enabled."
            : "Local Sources Only disabled.",
          "success",
          3000,
        );
      } catch (err) {
        this.showToast(
          err.message || "Failed to update Local Sources Only setting.",
          "error",
        );
      } finally {
        this.isUpdatingStrictLocal = false;
      }
    },

    get selectedPresetLabel() {
      if (!this.selectedPresetId) {
        return "Select a built-in or saved preset...";
      }
      const match =
        this.builtinPresets.find((p) => p.id === this.selectedPresetId) ||
        this.presets.find((p) => p.id === this.selectedPresetId);
      return match?.profile_name || "Select a built-in or saved preset...";
    },

    async selectPresetById(presetId) {
      this.selectedPresetId = presetId || "";
      this.closeDropdown("profile_preset");
      if (this.selectedPresetId) {
        await this.applySelectedPreset();
      }
    },

    selectCitationStyle(style) {
      if (!style) return;
      this.profile.citation_style = style;
      this.closeDropdown("citation_style");
    },

    get selectedCitationStyleOption() {
      return (
        this.citationStyleOptions.find(
          (o) => o.value === this.profile.citation_style,
        ) || this.citationStyleOptions[0]
      );
    },

    get selectedLanguageLabel() {
      const opt = this.languageOptions.find(
        (o) => o.value === this.newProjectForm.language,
      );
      return opt ? opt.label : "Vietnamese (vi)";
    },

    get selectedSourceTypeLabel() {
      const opt = this.sourceTypeOptions.find(
        (o) => o.value === this.sourceMetaForm.source_type,
      );
      return opt ? `${opt.label} (${opt.badge})` : "Book / Textbook (@book)";
    },
  };
}

window.scholarApp = scholarApp;
