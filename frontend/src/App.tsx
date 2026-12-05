import { useEffect, useMemo, useState, type FormEvent, type ReactNode } from "react";
import {
  Activity, AlertTriangle, Archive, ArrowDownRight, ArrowRight, BookOpen,
  Brain, Check, ChevronDown, ChevronLeft, Circle, Clock3, Command, FileText,
  FolderKanban, Globe2, Layers2, ListChecks, LockKeyhole, PanelLeftClose,
  MessageSquare, PanelLeftOpen, Plus, Search, Send, Settings2, ShieldCheck, Sparkles,
  TerminalSquare, Wrench, X, Zap,
} from "lucide-react";
import {
  demoApprovals, demoArtifacts, demoEvents, demoMemory, demoSources, demoTasks,
} from "./demo";
import {
  fetchV1Health, submitConversationMessage, submitV1Objective,
} from "./api";
import type {
  AgentEvent, ApprovalRequest, ConversationMessage, MemoryRecord, Task,
  V1HealthResponse, V1TaskResponse,
} from "./models";

type Section =
  | "Command Center" | "Conversation" | "Tasks" | "Approvals" | "Projects" | "Research"
  | "Memory" | "Artifacts" | "Skills" | "Activity" | "Settings";
type InspectorTab =
  | "Activity" | "Tools" | "Research" | "Observations" | "Decisions"
  | "Context" | "Approvals";

const navigation: { name: Section; icon: typeof Command }[] = [
  { name: "Command Center", icon: Command },
  { name: "Conversation", icon: MessageSquare },
  { name: "Tasks", icon: ListChecks },
  { name: "Approvals", icon: ShieldCheck },
  { name: "Projects", icon: FolderKanban },
  { name: "Research", icon: Globe2 },
  { name: "Memory", icon: Brain },
  { name: "Artifacts", icon: Archive },
  { name: "Skills", icon: Layers2 },
  { name: "Activity", icon: Activity },
];

const inspectorTabs: { name: InspectorTab; icon: typeof Command }[] = [
  { name: "Activity", icon: Activity },
  { name: "Tools", icon: Wrench },
  { name: "Research", icon: Globe2 },
  { name: "Observations", icon: ArrowDownRight },
  { name: "Decisions", icon: Sparkles },
  { name: "Context", icon: BookOpen },
  { name: "Approvals", icon: ShieldCheck },
];

const statusLabels: Record<Task["status"], string> = {
  pending: "Pending",
  running: "In progress",
  completed: "Completed",
  queued: "Not connected",
  failed: "Interrupted",
  denied: "Denied",
};

function readLocalTasks(): Task[] {
  try {
    const stored = localStorage.getItem("veda-local-task-records");
    if (!stored) return [];
    const parsed: unknown = JSON.parse(stored);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is Task =>
        typeof item === "object" && item !== null &&
        "id" in item && typeof item.id === "string" &&
        "objective" in item && typeof item.objective === "string" &&
        "plan" in item && Array.isArray(item.plan),
    );
  } catch {
    return [];
  }
}

function taskFromResponse(response: V1TaskResponse): Task {
  const { result } = response;
  const observations = new Map(
    result.observations.map((observation) => [observation.step_name, observation]),
  );
  return {
    id: response.task_id,
    name: result.task.description.length > 44
      ? `${result.task.description.slice(0, 44)}…`
      : result.task.description,
    objective: result.task.description,
    status: result.status,
    createdAt: new Intl.DateTimeFormat(undefined, {
      dateStyle: "medium", timeStyle: "short",
    }).format(new Date(response.created_at)),
    project: "V1 local workspace",
    plan: result.plan.steps.map((step, index) => ({
      id: `${response.task_id}-${index}`,
      name: step.name,
      tool: step.tool,
      status: step.status,
      detail: observations.get(step.name)?.error ?? undefined,
    })),
    execution: result,
  };
}

function App() {
  const [section, setSection] = useState<Section>("Command Center");
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>("Activity");
  const [tasks, setTasks] = useState<Task[]>(() => [...readLocalTasks(), ...demoTasks]);
  const [selectedTaskId, setSelectedTaskId] = useState("demo-workspace");
  const [collapsed, setCollapsed] = useState(false);
  const [objective, setObjective] = useState("");
  const [taskSearch, setTaskSearch] = useState("");
  const [memorySearch, setMemorySearch] = useState("");
  const [expandedEvent, setExpandedEvent] = useState<string | null>("e2");
  const [approvals, setApprovals] = useState<ApprovalRequest[]>(demoApprovals);
  const [toast, setToast] = useState("");
  const [apiHealth, setApiHealth] = useState<V1HealthResponse | null>(null);
  const [apiChecking, setApiChecking] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [objectiveError, setObjectiveError] = useState("");
  const [conversationSessionId, setConversationSessionId] = useState(
    () => crypto.randomUUID(),
  );
  const [conversationMessages, setConversationMessages] = useState<ConversationMessage[]>([]);
  const [conversationInput, setConversationInput] = useState("");
  const [conversationLoading, setConversationLoading] = useState(false);
  const [conversationError, setConversationError] = useState("");

  useEffect(() => {
    let active = true;
    fetchV1Health()
      .then((health) => {
        if (active) setApiHealth(health);
      })
      .catch(() => {
        if (active) setApiHealth(null);
      })
      .finally(() => {
        if (active) setApiChecking(false);
      });
    return () => {
      active = false;
    };
  }, []);

  const selectedTask = tasks.find((task) => task.id === selectedTaskId) ?? tasks[0];
  const taskEvents = selectedTask?.demo
    ? demoEvents.filter((event) => event.taskId === selectedTask.id)
    : [];

  const filteredTasks = useMemo(
    () => tasks.filter((task) =>
      `${task.name} ${task.objective} ${task.project}`.toLowerCase().includes(taskSearch.toLowerCase()),
    ),
    [tasks, taskSearch],
  );

  async function startTask(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const value = objective.trim();
    if (!value || submitting || !apiHealth) return;
    setSubmitting(true);
    setObjectiveError("");
    try {
      const response = await submitV1Objective(value);
      const newTask = taskFromResponse(response);
      const localTasks = [
        newTask,
        ...tasks.filter((task) => !task.demo && task.id !== newTask.id),
      ];
      setTasks([...localTasks, ...demoTasks]);
      setSelectedTaskId(newTask.id);
      setObjective("");
      setSection("Command Center");
      try {
        localStorage.setItem("veda-local-task-records", JSON.stringify(localTasks));
      } catch {
        setObjectiveError("VEDA returned a result, but this browser could not save the task history.");
      }
    } catch (error) {
      const message = error instanceof Error
        ? error.message
        : "The V1 task request failed.";
      setObjectiveError(message);
      if (message.startsWith("Cannot reach the local VEDA API")) {
        setApiHealth(null);
      }
    } finally {
      setSubmitting(false);
    }
  }

  async function sendConversationMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = conversationInput.trim();
    if (!message || conversationLoading || !apiHealth) return;

    setConversationMessages((current) => [
      ...current,
      { id: crypto.randomUUID(), role: "user", content: message },
    ]);
    setConversationInput("");
    setConversationLoading(true);
    setConversationError("");
    try {
      const response = await submitConversationMessage(
        conversationSessionId,
        message,
      );
      setConversationMessages((current) => [
        ...current,
        {
          id: crypto.randomUUID(),
          role: "assistant",
          content: response.response,
        },
      ]);
    } catch (error) {
      const message = error instanceof Error
        ? error.message
        : "The conversation request failed.";
      setConversationError(
        message,
      );
      if (message.startsWith("Cannot reach the local VEDA API")) {
        setApiHealth(null);
      }
    } finally {
      setConversationLoading(false);
    }
  }

  function startNewConversation() {
    if (conversationLoading) return;
    setConversationSessionId(crypto.randomUUID());
    setConversationMessages([]);
    setConversationInput("");
    setConversationError("");
  }

  function decideApproval(id: string, status: "approved" | "denied") {
    setApprovals((current) =>
      current.map((approval) => approval.id === id ? { ...approval, status } : approval),
    );
    setToast(status === "approved"
      ? "Demo decision recorded — no operation was executed."
      : "Demo request denied — no operation was executed.");
    window.setTimeout(() => setToast(""), 3800);
  }

  function navigate(next: Section) {
    setSection(next);
    if (next === "Command Center") setInspectorTab("Activity");
  }

  return (
    <div className={`app-shell${collapsed ? " nav-collapsed" : ""}`}>
      <aside className="sidebar">
        <div className="brand-row">
          <div className="brand-mark"><span /></div>
          {!collapsed && <div className="brand-copy"><strong>VEDA</strong><span>PERSONAL INTELLIGENCE</span></div>}
          <button className="icon-button collapse-button" onClick={() => setCollapsed(!collapsed)} aria-label={collapsed ? "Expand navigation" : "Collapse navigation"}>
            {collapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
          </button>
        </div>
        {!collapsed && <div className="workspace-switch"><span className="workspace-avatar">V</span><span className="workspace-name">VEDA workspace<small>Local environment</small></span><ChevronDown size={14} /></div>}
        <div className="nav-label">{!collapsed && "WORKSPACE"}</div>
        <nav className="primary-nav" aria-label="Primary navigation">
          {navigation.map(({ name, icon: Icon }) => (
            <button key={name} className={`nav-item${section === name ? " active" : ""}`} onClick={() => navigate(name)} title={collapsed ? name : undefined} aria-label={name}>
              <Icon size={17} strokeWidth={1.8} /><span>{!collapsed && name}</span>
              {name === "Tasks" && !collapsed && <span className="nav-count">{tasks.length}</span>}
            </button>
          ))}
        </nav>
        {!collapsed && (
          <div className="sidebar-lower">
            <div className="nav-label">SYSTEM</div>
            <button className={`nav-item${section === "Settings" ? " active" : ""}`} onClick={() => navigate("Settings")} aria-label="Settings"><Settings2 size={17} /><span>Settings</span></button>
            <div className="connection-card">
              <span className={`connection-dot${apiHealth ? " online" : ""}`} /><div><strong>{apiHealth ? "V1 API connected" : "Local mode"}</strong><small>{apiHealth ? apiHealth.write_approval_enabled ? "Writes enabled at API startup" : "Writes disabled by default" : apiChecking ? "Checking local API…" : "Backend not connected"}</small></div>
              <LockKeyhole size={14} />
            </div>
            <div className="user-row"><div className="user-avatar">R</div><div><strong>Workspace owner</strong><small>Private environment</small></div><ChevronDown size={14} /></div>
          </div>
        )}
      </aside>

      <main className="main-area">
        <header className="topbar">
          <div className="breadcrumbs"><span>VEDA</span><ChevronLeft size={13} className="crumb-chevron" /><strong>{section}</strong></div>
          <div className="topbar-right">
            <span className="demo-pill"><span /> {apiHealth ? "V1 API CONNECTED" : apiChecking ? "CHECKING API" : "DEMO MODE"}</span>
            <span className="top-separator" />
            <span className="date-label">{new Intl.DateTimeFormat(undefined, { weekday: "short", month: "short", day: "numeric" }).format(new Date())}</span>
            <button className="icon-button top-menu" aria-label="Open settings" onClick={() => navigate("Settings")}><Settings2 size={17} /></button>
          </div>
        </header>
        <div className="demo-notice">
          <div className="demo-notice-icon">{apiHealth ? <ShieldCheck size={14} /> : <AlertTriangle size={14} />}</div>
          <span><strong>{apiHealth ? "V1 LOCAL API" : "DEMO ENVIRONMENT"}</strong><span className="notice-divider">/</span> {apiHealth ? "Command Center uses the controlled task runtime. Conversation uses the configured LLM provider without executing tools." : "Local V1 API is offline. Start it to enable task execution and conversation."}</span>
          <button aria-label="Dismiss demo notice" onClick={(event) => event.currentTarget.parentElement?.classList.add("dismissed")}><X size={14} /></button>
        </div>
        <div className="page-scroll">
          {section === "Command Center" && selectedTask && (
            <CommandWorkspace
              task={selectedTask}
              tasks={tasks}
              events={taskEvents}
              objective={objective}
              setObjective={setObjective}
              onSubmit={startTask}
              apiHealth={apiHealth}
              apiChecking={apiChecking}
              submitting={submitting}
              objectiveError={objectiveError}
              onSelectTask={setSelectedTaskId}
              onNavigate={navigate}
              inspectorTab={inspectorTab}
              setInspectorTab={setInspectorTab}
              approvals={approvals}
              expandedEvent={expandedEvent}
              setExpandedEvent={setExpandedEvent}
              onDecision={decideApproval}
            />
          )}
          {section === "Conversation" && (
            <ConversationView
              apiHealth={apiHealth}
              apiChecking={apiChecking}
              messages={conversationMessages}
              input={conversationInput}
              loading={conversationLoading}
              error={conversationError}
              onInputChange={setConversationInput}
              onSubmit={sendConversationMessage}
              onNewConversation={startNewConversation}
            />
          )}
          {section === "Tasks" && (
            <TasksView tasks={filteredTasks} selectedTask={selectedTask} search={taskSearch} setSearch={setTaskSearch} onSelect={setSelectedTaskId} onNew={() => navigate("Command Center")} />
          )}
          {section === "Approvals" && <ApprovalCenter approvals={approvals} onDecision={decideApproval} />}
          {section === "Projects" && <ProjectsView tasks={tasks} onOpenTasks={() => navigate("Tasks")} />}
          {section === "Research" && <ResearchView />}
          {section === "Memory" && <MemoryView search={memorySearch} setSearch={setMemorySearch} />}
          {section === "Artifacts" && <ArtifactsView />}
          {section === "Skills" && <SkillsView />}
          {section === "Activity" && <ActivityView events={demoEvents} />}
          {section === "Settings" && <SettingsView apiHealth={apiHealth} />}
        </div>
      </main>
      {toast && <div className="toast"><ShieldCheck size={16} />{toast}</div>}
    </div>
  );
}

interface CommandWorkspaceProps {
  task: Task;
  tasks: Task[];
  events: AgentEvent[];
  objective: string;
  setObjective: (value: string) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
  apiHealth: V1HealthResponse | null;
  apiChecking: boolean;
  submitting: boolean;
  objectiveError: string;
  onSelectTask: (id: string) => void;
  onNavigate: (section: Section) => void;
  inspectorTab: InspectorTab;
  setInspectorTab: (tab: InspectorTab) => void;
  approvals: ApprovalRequest[];
  expandedEvent: string | null;
  setExpandedEvent: (id: string | null) => void;
  onDecision: (id: string, status: "approved" | "denied") => void;
}

function CommandWorkspace(props: CommandWorkspaceProps) {
  const { task } = props;
  const doneSteps = task.plan.filter(
    (step) => step.status === "completed" || step.status === "succeeded",
  ).length;
  const progress = task.plan.length ? Math.round((doneSteps / task.plan.length) * 100) : 0;
  const systemStatus = props.submitting
    ? "V1 EXECUTING"
    : props.apiHealth
      ? "V1 READY"
      : props.apiChecking ? "CHECKING API" : "API OFFLINE";
  return (
    <div className="command-layout">
      <section className="command-column">
        <div className="section-eyebrow"><span className="live-mark" /> COMMAND ENVIRONMENT <span className="eyebrow-line" /></div>
        <div className="command-heading">
          <div><h1>Command Center</h1><p>Direct an objective. Inspect every recorded action.</p></div>
          <div className="system-state"><span className={`state-dot${props.apiHealth ? " online" : ""}`} /> {systemStatus}</div>
        </div>
        <form className="objective-composer" onSubmit={props.onSubmit}>
          <div className="composer-topline"><span><Command size={14} /> NEW OBJECTIVE</span><span className="composer-scope"><LockKeyhole size={12} /> {props.apiHealth ? "LOCAL V1 RUNTIME" : "LOCAL API REQUIRED"}</span></div>
          <textarea
            value={props.objective}
            onChange={(event) => props.setObjective(event.target.value)}
            placeholder="Describe an objective for VEDA…"
            rows={2}
            aria-label="New objective"
          />
          <div className="composer-footer">
            <span>{props.apiHealth ? "Runs registered V1 tools in the configured workspace." : "Start the local V1 API to enable execution."}</span>
            <button type="submit" disabled={!props.objective.trim() || !props.apiHealth || props.submitting}><span>{props.submitting ? "Executing…" : "Run V1 task"}</span><ArrowRight size={15} /></button>
          </div>
          {props.objectiveError && <div className="objective-error" role="alert">{props.objectiveError}</div>}
        </form>

        <div className="workspace-block">
          <div className="block-heading">
            <div><span className="block-kicker">SELECTED TASK</span><span className="task-id">{task.id.toUpperCase()}</span></div>
            <button className="quiet-button" onClick={() => props.onNavigate("Tasks")}>All tasks <ArrowRight size={13} /></button>
          </div>
          <div className="selected-task-head">
            <div className="task-title-group"><h2>{task.name}</h2><p>{task.objective}</p></div>
            <StatusTag status={task.status} />
          </div>
          <div className="task-meta-line">
            <span><Clock3 size={13} /> {task.createdAt}</span><span><FolderKanban size={13} /> {task.project}</span>
            <span className="mono-muted">{task.demo ? "DEMO RECORD" : task.execution ? "V1 EXECUTION" : "LOCAL RECORD"}</span>
          </div>
          <div className="plan-head"><div><span className="block-kicker">PLAN</span><span className="plan-count">{task.plan.length} steps</span></div><span className="progress-caption">{task.plan.length ? `${doneSteps} of ${task.plan.length} complete` : "Not generated"}</span></div>
          {task.plan.length ? (
            <div className="plan-list">
              {task.plan.map((step, index) => (
                <div className={`plan-row ${step.status}`} key={step.id}>
                  <div className="step-marker">{step.status === "completed" || step.status === "succeeded" ? <Check size={12} /> : step.status === "running" ? <span /> : step.status === "failed" || step.status === "denied" ? <X size={11} /> : <span className="step-number">{String(index + 1).padStart(2, "0")}</span>}</div>
                  <div className="step-copy"><strong>{step.name}</strong>{step.detail && <small>{step.detail}</small>}</div>
                  <span className="step-tool">{step.tool ?? "PLANNING"}</span>
                  <span className={`step-status ${step.status}`}>{step.status}</span>
                </div>
              ))}
            </div>
          ) : (
            <div className="empty-plan"><div className="empty-plan-symbol"><Zap size={17} /></div><div><strong>Plan not available</strong><p>{task.demo ? "This demonstration record does not contain a plan." : "This local task record has no V1 execution result."}</p></div><span className="not-connected-label">NO RESULT</span></div>
          )}
          <div className="progress-track"><span style={{ width: `${progress}%` }} /></div>
          {task.execution?.error && <div className="execution-error"><strong>V1 result:</strong> {task.execution.error}</div>}
          {task.execution?.verifier && <div className={`verification-result${task.execution.verifier.success ? " success" : " failure"}`}><ShieldCheck size={14} /><span>Independent verification {task.execution.verifier.success ? "passed" : "failed"}</span>{typeof task.execution.verifier.evidence.path === "string" && <code>{task.execution.verifier.evidence.path}</code>}</div>}
        </div>

        <div className="recent-task-strip">
          <div className="strip-heading"><span className="block-kicker">RECENT TASKS</span><button className="quiet-button" onClick={() => props.onNavigate("Tasks")}>Browse <ArrowRight size={13} /></button></div>
          <div className="recent-task-list">
            {props.tasks.slice(0, 3).map((recent) => (
              <button key={recent.id} className={`recent-task${recent.id === task.id ? " selected" : ""}`} onClick={() => props.onSelectTask(recent.id)}>
                <span className={`recent-status ${recent.status}`} />
                <span className="recent-copy"><strong>{recent.name}</strong><small>{recent.project} · {recent.createdAt}</small></span>
                <span className={`mini-status ${recent.status}`}>{statusLabels[recent.status]}</span>
              </button>
            ))}
          </div>
        </div>
        <div className="workspace-footnote"><ShieldCheck size={14} /> {task.execution ? "Execution and security decisions returned by the local Python V1 runtime." : "Demo task activity is illustrative; V1 tools are only shown as executed when a real result is present."}</div>
      </section>
      <IntelligencePanel {...props} />
    </div>
  );
}

interface ConversationViewProps {
  apiHealth: V1HealthResponse | null;
  apiChecking: boolean;
  messages: ConversationMessage[];
  input: string;
  loading: boolean;
  error: string;
  onInputChange: (value: string) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
  onNewConversation: () => void;
}

function ConversationView(props: ConversationViewProps) {
  return (
    <div className="content-page conversation-page">
      <PageHeader
        eyebrow="VEDA / CONVERSATION"
        title="Conversation"
        description="Ask questions and explore ideas without starting a task or running tools."
        action={
          <button
            className="quiet-button"
            onClick={props.onNewConversation}
            disabled={props.loading}
          >
            <Plus size={14} /> New conversation
          </button>
        }
      />
      <section className="conversation-shell" aria-label="Conversation">
        <div className="conversation-privacy">
          <LockKeyhole size={14} />
          <span>
            Separate from task execution. This session is temporary and is cleared
            when VEDA restarts.
          </span>
        </div>
        <div className="conversation-thread" aria-live="polite">
          {!props.messages.length && !props.loading && (
            <div className="conversation-empty">
              <MessageSquare size={22} />
              <strong>What would you like to discuss?</strong>
              <span>
                Ask a question, request an explanation, or think through an idea.
              </span>
            </div>
          )}
          {props.messages.map((message) => (
            <article
              className={`conversation-message ${message.role}`}
              key={message.id}
            >
              <span>{message.role === "user" ? "YOU" : "VEDA"}</span>
              <p>{message.content}</p>
            </article>
          ))}
          {props.loading && (
            <div className="conversation-loading" role="status">
              <span className="live-mark" /> VEDA is responding…
            </div>
          )}
        </div>
        {props.error && (
          <div className="conversation-error" role="alert">
            {props.error}
          </div>
        )}
        <form className="conversation-composer" onSubmit={props.onSubmit}>
          <textarea
            value={props.input}
            onChange={(event) => props.onInputChange(event.target.value)}
            placeholder="Write a message…"
            maxLength={4000}
            rows={3}
            aria-label="Message"
          />
          <div className="conversation-composer-footer">
            <span>
              {props.apiChecking
                ? "Checking local API…"
                : props.apiHealth
                  ? "Conversation does not have access to tools or files."
                  : "Start the local VEDA API to enable conversation."}
            </span>
            <span className="conversation-count">{props.input.length}/4000</span>
            <button
              type="submit"
              className="primary-button"
              disabled={
                !props.input.trim() ||
                !props.apiHealth ||
                props.apiChecking ||
                props.loading
              }
            >
              {props.loading ? "Sending…" : "Send"}
              <Send size={14} />
            </button>
          </div>
        </form>
      </section>
    </div>
  );
}

function IntelligencePanel({
  task, events, inspectorTab, setInspectorTab, approvals, expandedEvent, setExpandedEvent, onDecision,
}: CommandWorkspaceProps) {
  const execution = task.execution;
  const visibleEvents = events.filter((event) => {
    if (inspectorTab === "Tools") return event.kind === "tool";
    if (inspectorTab === "Observations") return event.kind === "observation";
    if (inspectorTab === "Decisions") return event.kind === "decision";
    return inspectorTab === "Activity";
  });
  let content: ReactNode;
  if (execution && inspectorTab === "Context") {
    content = <div className="context-list"><div className="context-item"><span>OBJECTIVE SOURCE</span><strong>User-provided</strong><small>Untrusted input · task-scoped</small></div><div className="context-item"><span>RUNTIME</span><strong>Python V1</strong><small>Deterministic planner and registered tools</small></div><div className="context-item"><span>WORKSPACE</span><strong>Configured local workspace</strong><small>Filesystem path omitted from API response</small></div></div>;
  } else if (execution && inspectorTab === "Decisions") {
    content = <EmptyState title="No decision record exposed by V1" detail="This runtime returns plans and tool results, but not planner decision rationales." />;
  } else if (execution && inspectorTab === "Research") {
    content = <EmptyState title="No V1 research tools" detail="The current Python V1 registry does not provide web research." />;
  } else if (execution && inspectorTab === "Approvals") {
    const denied = execution.observations.filter((observation) => !observation.success);
    content = denied.length
      ? <V1ExecutionPanel execution={execution} tab="Approvals" />
      : <EmptyState title="No V1 permission denial recorded" detail="This result contains no denied tool observations. Write approval is configured when the API starts." />;
  } else if (execution) {
    content = <V1ExecutionPanel execution={execution} tab={inspectorTab} />;
  } else if (inspectorTab === "Context") {
    content = <div className="context-list"><div className="context-item"><span>OBJECTIVE SOURCE</span><strong>User-provided</strong><small>Untrusted input · task-scoped</small></div><div className="context-item"><span>WORKSPACE</span><strong>Not connected</strong><small>No filesystem access from this interface</small></div><div className="context-item"><span>MEMORY</span><strong>No live retrieval</strong><small>Memory panel contains demo records only</small></div></div>;
  } else if (inspectorTab === "Approvals") {
    const pending = approvals.filter((approval) => approval.status === "pending");
    content = pending.length ? <ApprovalList approvals={pending} onDecision={onDecision} /> : <EmptyState title="No pending approvals" detail="There are no demo requests awaiting a decision." />;
  } else if (inspectorTab === "Research") {
    content = <div className="empty-panel-state"><Globe2 size={21} /><strong>No connected research events</strong><span>Sources shown in Research are demo references, not live retrieval.</span></div>;
  } else {
    content = visibleEvents.length ? <EventList events={visibleEvents} expandedEvent={expandedEvent} setExpandedEvent={setExpandedEvent} /> : <EmptyState title={`No ${inspectorTab.toLowerCase()} recorded`} detail="Events will appear here when the backend emits them." />;
  }
  const visibleCount = execution
    ? inspectorTab === "Activity"
      ? execution.plan.steps.length + execution.observations.length + (execution.verifier ? 1 : 0)
      : inspectorTab === "Tools" || inspectorTab === "Observations"
        ? execution.observations.length
        : inspectorTab === "Approvals"
          ? execution.observations.filter((observation) => !observation.success).length
          : 0
    : inspectorTab === "Approvals"
      ? approvals.filter((item) => item.status === "pending").length
      : visibleEvents.length;
  return (
    <aside className="inspector">
      <div className="inspector-heading"><div><span className="block-kicker">LIVE INTELLIGENCE</span><span className="inspector-title">Inspector</span></div><span className="demo-inline">{execution ? "V1 RESULT" : "DEMO DATA"}</span></div>
      <div className="inspector-tabs" role="tablist" aria-label="Intelligence views">
        {inspectorTabs.map(({ name, icon: Icon }) => (
          <button key={name} className={`inspector-tab${inspectorTab === name ? " active" : ""}`} onClick={() => setInspectorTab(name)} role="tab" aria-selected={inspectorTab === name} title={name}>
            <Icon size={14} /><span>{name}</span>{name === "Approvals" && approvals.some((item) => item.status === "pending") && <i />}
          </button>
        ))}
      </div>
      <div className="inspector-stream">
        <div className="stream-label"><span>{inspectorTab.toUpperCase()}</span><span>{visibleCount} {inspectorTab === "Approvals" ? "PENDING" : "EVENTS"}</span></div>
        {content}
      </div>
      <div className="inspector-footer"><span className={`stream-connection${execution ? " connected" : ""}`} /><span>{execution ? "V1 RESULT · Local runtime response" : "DEMO STREAM · No SSE connection"}</span></div>
    </aside>
  );
}

function V1ExecutionPanel({ execution, tab }: { execution: NonNullable<Task["execution"]>; tab: InspectorTab }) {
  const failed = execution.observations.filter((observation) => !observation.success);
  if (tab === "Approvals") {
    return <div className="actual-results">{failed.map((observation, index) => {
      const approvalRequired = observation.error?.includes("require_approval") ?? false;
      return <article className={`actual-observation${approvalRequired ? " approval-required" : " failed"}`} key={`${observation.step_name}-${index}`}>
        <div className="actual-observation-heading"><strong>{approvalRequired ? "Approval required by V1 policy" : "Tool denied or failed"}</strong><span>{observation.tool}</span></div>
        <p>{observation.error ?? "Tool execution did not succeed."}</p>
        <small>No action was authorized by the frontend.</small>
      </article>;
    })}</div>;
  }
  if (tab === "Activity") {
    return <div className="actual-results">
      <div className="actual-run-status"><span>PYTHON V1 RESULT</span><strong className={execution.status}>{execution.status.toUpperCase()}</strong></div>
      {execution.error && <p className="actual-run-error">{execution.error}</p>}
      <div className="detail-label">PLAN STEP RESULTS</div>
      {execution.plan.steps.map((step, index) => <div className={`actual-step ${step.status}`} key={`${step.name}-${index}`}><span>{String(index + 1).padStart(2, "0")}</span><strong>{step.name}</strong><code>{step.tool}</code><small>{step.status}</small></div>)}
      <div className="detail-label">TOOL OBSERVATIONS</div>
      {execution.observations.length ? execution.observations.map((observation, index) => <div className="actual-observation-summary" key={`${observation.step_name}-${index}`}><span className={observation.success ? "success-dot" : "failure-dot"} /><div><strong>{observation.step_name}</strong><small>{observation.tool} · {observation.success ? "success" : "failed"}</small>{observation.error && <p>{observation.error}</p>}</div></div>) : <div className="empty-inline">No tool observations were returned.</div>}
      {execution.verifier && <div className={`actual-verification${execution.verifier.success ? " success" : " failure"}`}><ShieldCheck size={14} /><span>Independent verification {execution.verifier.success ? "passed" : "failed"}</span></div>}
    </div>;
  }
  if (tab === "Tools" || tab === "Observations") {
    return <div className="actual-results">
      {!execution.observations.length && <EmptyState title="No tool observations" detail="The V1 runtime returned no tool results for this task." />}
      {execution.observations.map((observation, index) => {
        const step = execution.plan.steps.find((item) => item.name === observation.step_name);
        return <details className={`actual-observation${observation.success ? "" : " failed"}`} key={`${observation.step_name}-${index}`}>
          <summary><span className={observation.success ? "success-dot" : "failure-dot"} /><strong>{observation.tool}</strong><small>{observation.success ? "success" : "failed"}</small></summary>
          <div className="actual-observation-body"><span>{observation.step_name}</span>
            {step && <><div className="detail-label">ARGUMENTS</div><pre>{JSON.stringify(step.arguments, null, 2)}</pre></>}
            <div className="detail-label">RESULT EVIDENCE</div><pre>{JSON.stringify(observation.evidence, null, 2)}</pre>
            {observation.error && <p>{observation.error}</p>}
          </div>
        </details>;
      })}
    </div>;
  }
  return <EmptyState title="No V1 record for this view" detail="The V1 response contains task, plan, observations, and verification only." />;
}

function EventList({ events, expandedEvent, setExpandedEvent }: { events: AgentEvent[]; expandedEvent: string | null; setExpandedEvent: (id: string | null) => void }) {
  return <div className="event-list">
    {events.map((event) => {
      const expanded = expandedEvent === event.id;
      return <div className={`event-entry ${event.kind}`} key={event.id}>
        <button className="event-trigger" onClick={() => setExpandedEvent(expanded ? null : event.id)} aria-expanded={expanded}>
          <EventMarker kind={event.kind} />
          <span className="event-copy"><strong>{event.title}</strong><small>{event.detail}</small></span>
          <time>{event.timestamp}</time>
        </button>
        {expanded && <div className="event-detail">
          <div className="detail-meta"><span>RECORDED EVENT</span><span>{event.id.toUpperCase()}</span></div>
          <p>{event.detail}</p>
          {event.toolCall && <><div className="detail-label">TOOL ARGUMENTS</div><pre>{JSON.stringify(event.toolCall.arguments, null, 2)}</pre><div className="tool-result-row"><TerminalSquare size={13} /><span>{event.toolResult?.summary ?? "No result recorded"}</span><small>{event.toolCall.durationMs} ms</small></div></>}
          <div className="event-origin">Sample event · not a live execution</div>
        </div>}
      </div>;
    })}
  </div>;
}

function EventMarker({ kind }: { kind: AgentEvent["kind"] }) {
  const icon = kind === "tool" ? <Wrench size={12} /> : kind === "decision" ? <Sparkles size={12} /> : kind === "approval" ? <ShieldCheck size={12} /> : kind === "observation" ? <ArrowDownRight size={12} /> : <Check size={12} />;
  return <span className={`event-marker ${kind}`}>{icon}</span>;
}

function ApprovalList({ approvals, onDecision }: { approvals: ApprovalRequest[]; onDecision: (id: string, status: "approved" | "denied") => void }) {
  return <div className="approval-list">
    {approvals.map((approval) => <div className="approval-item" key={approval.id}>
      <div className="approval-title-line"><span className="approval-warning"><ShieldCheck size={14} /></span><strong>{approval.action}</strong></div>
      <div className="approval-resource">{approval.target}</div>
      <p>{approval.reason}</p>
      <div className="approval-facts"><span>RISK <b className={approval.risk}>{approval.risk}</b></span><span>SCOPE <b>{approval.scope}</b></span><span>REVERSIBLE <b>{approval.reversible ? "Yes" : "No"}</b></span></div>
      <div className="approval-demo-note">DEMO REQUEST · Decision does not authorize or perform a real operation.</div>
      <div className="approval-actions"><button className="deny-button" onClick={() => onDecision(approval.id, "denied")}>Deny</button><button className="approve-button" onClick={() => onDecision(approval.id, "approved")}>Record demo approval</button></div>
    </div>)}
  </div>;
}

function ApprovalCenter({ approvals, onDecision }: { approvals: ApprovalRequest[]; onDecision: (id: string, status: "approved" | "denied") => void }) {
  const pending = approvals.filter((approval) => approval.status === "pending");
  const decided = approvals.filter((approval) => approval.status !== "pending");
  return <div className="content-page">
    <PageHeader eyebrow="SECURITY / AUTHORIZATION" title="Approval Center" description="Review the exact operation, target, risk and scope before recording a decision." />
    <div className="approval-center-banner"><ShieldCheck size={16} /><span><strong>Demo approval workflow</strong> Decisions here do not grant backend permissions or execute operations.</span><span className="demo-inline">NO BACKEND CONNECTION</span></div>
    <section className="approval-center-section">
      <div className="approval-center-heading"><span>PENDING REVIEW</span><span>{pending.length.toString().padStart(2, "0")}</span></div>
      {pending.length ? <ApprovalList approvals={pending} onDecision={onDecision} /> : <EmptyState title="No pending requests" detail="New requests will appear when the connected agent asks for authorization." />}
    </section>
    <section className="approval-center-section history-approvals">
      <div className="approval-center-heading"><span>DECISION HISTORY</span><span>{decided.length.toString().padStart(2, "0")}</span></div>
      {decided.length ? decided.map((approval) => <div className={`approval-history-row ${approval.status}`} key={approval.id}><span className="history-decision-icon">{approval.status === "approved" ? <Check size={14} /> : <X size={14} />}</span><div><strong>{approval.action}</strong><small>{approval.target} · {approval.scope}</small></div><span className="decision-label">{approval.status} · demo only</span></div>) : <div className="empty-inline">Recorded decisions will appear here.</div>}
    </section>
  </div>;
}

function StatusTag({ status }: { status: Task["status"] }) {
  return <span className={`status-tag ${status}`}><i />{statusLabels[status]}</span>;
}

function EmptyState({ title, detail }: { title: string; detail: string }) {
  return <div className="empty-state"><Circle size={16} /><strong>{title}</strong><span>{detail}</span></div>;
}

function PageHeader({ eyebrow, title, description, action }: { eyebrow: string; title: string; description: string; action?: ReactNode }) {
  return <div className="page-heading"><div><div className="section-eyebrow">{eyebrow}<span className="eyebrow-line" /></div><h1>{title}</h1><p>{description}</p></div>{action}</div>;
}

function TasksView({ tasks, selectedTask, search, setSearch, onSelect, onNew }: { tasks: Task[]; selectedTask?: Task; search: string; setSearch: (value: string) => void; onSelect: (id: string) => void; onNew: () => void }) {
  return <div className="content-page">
    <PageHeader eyebrow="WORKSPACE / TASK RECORDS" title="Tasks" description="Browse objectives, execution records, and task state." action={<button className="primary-button" onClick={onNew}><Plus size={15} /> New objective</button>} />
    <div className="task-browser">
      <div className="task-browser-list">
        <div className="list-toolbar"><span>{tasks.length} RECORDS</span><label className="search-field"><Search size={14} /><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Filter tasks" /></label></div>
        {tasks.map((task) => <button key={task.id} onClick={() => onSelect(task.id)} className={`task-browser-row${task.id === selectedTask?.id ? " selected" : ""}`}>
          <span className={`recent-status ${task.status}`} /><span className="recent-copy"><strong>{task.name}</strong><small>{task.project} · {task.createdAt}</small></span><StatusTag status={task.status} /><ArrowRight size={14} />
        </button>)}
        {!tasks.length && <EmptyState title="No matching tasks" detail="Try another search or start a new objective." />}
      </div>
      {selectedTask && <div className="task-detail-pane">
        <div className="detail-meta"><span>TASK DETAIL</span><span>{selectedTask.id.toUpperCase()}</span></div>
        <div className="task-detail-title"><h2>{selectedTask.name}</h2><StatusTag status={selectedTask.status} /></div>
        <p className="task-objective">{selectedTask.objective}</p>
        <div className="detail-facts"><span>CREATED<strong>{selectedTask.createdAt}</strong></span><span>PROJECT<strong>{selectedTask.project}</strong></span><span>PLAN<strong>{selectedTask.plan.length ? `${selectedTask.plan.length} steps` : "Not generated"}</strong></span></div>
        <div className="detail-section-title">Execution record <span>{selectedTask.demo ? "DEMO" : selectedTask.execution ? "V1 RESULT" : "NOT CONNECTED"}</span></div>
        {selectedTask.plan.length ? selectedTask.plan.map((step) => <div className={`history-row ${step.status}`} key={step.id}><EventMarker kind={step.status === "failed" ? "system" : step.tool ? "tool" : "decision"} /><strong>{step.name}</strong><span>{step.status}</span></div>) : <div className="empty-inline">Execution will appear when the backend is connected.</div>}
      </div>}
    </div>
  </div>;
}

function ProjectsView({ tasks, onOpenTasks }: { tasks: Task[]; onOpenTasks: () => void }) {
  const vedaTasks = tasks.filter((task) => task.project === "VEDA");
  return <div className="content-page"><PageHeader eyebrow="WORKSPACE / PROJECTS" title="Projects" description="Project context and associated task records." />
    <section className="project-sheet">
      <div className="project-sheet-head"><div className="project-monogram">V</div><div><span className="block-kicker">LOCAL PROJECT</span><h2>VEDA</h2><p>Private personal intelligence workspace</p></div><span className="demo-inline">DEMO CONTEXT</span></div>
      <div className="project-facts"><div><span>TASK RECORDS</span><strong>{vedaTasks.length}</strong></div><div><span>MEMORY STATUS</span><strong>Not connected</strong></div><div><span>WORKSPACE ACCESS</span><strong>Not connected</strong></div></div>
      <div className="detail-section-title">Recent tasks <button className="quiet-button" onClick={onOpenTasks}>View tasks <ArrowRight size={13} /></button></div>
      {vedaTasks.map((task) => <div className="history-row" key={task.id}><StatusTag status={task.status} /><strong>{task.name}</strong><span>{task.createdAt}</span></div>)}
    </section>
    <div className="scope-note"><LockKeyhole size={15} /> This frontend does not access project files or persistent backend memory.</div>
  </div>;
}

function ResearchView() {
  const [query, setQuery] = useState("");
  const filtered = demoSources.filter((source) => `${source.title} ${source.publisher}`.toLowerCase().includes(query.toLowerCase()));
  return <div className="content-page"><PageHeader eyebrow="KNOWLEDGE / RESEARCH" title="Research" description="Source references and evidence collected for a task." />
    <div className="research-toolbar"><div><span className="block-kicker">SOURCE COLLECTION</span><span className="demo-inline">DEMO REFERENCES</span></div><label className="search-field"><Search size={14} /><input value={query} onChange={(event) => setQuery(event.target.value)} placeholder="Filter sources" /></label></div>
    <div className="research-query-row"><Globe2 size={16} /><span className="query-label">QUERY</span><strong>local-first application design patterns</strong><span className="query-time">Yesterday, 16:19 · DEMO</span></div>
    <div className="source-list">{filtered.map((source, index) => <article className="source-row" key={source.id}><span className="source-index">{String(index + 1).padStart(2, "0")}</span><div className="source-content"><a href={source.url} target="_blank" rel="noreferrer">{source.title}<ArrowRight size={13} /></a><div className="source-host">{source.publisher} <span>·</span> {source.url}</div><p>{source.excerpt}</p><small>Retrieved {source.retrievedAt} · Demo reference, not live research</small></div><Globe2 size={15} className="source-icon" /></article>)}</div>
    {!filtered.length && <EmptyState title="No matching sources" detail="Try another query." />}
    <div className="scope-note"><AlertTriangle size={15} /> These example references were not retrieved during a live VEDA session.</div>
  </div>;
}

function MemoryView({ search, setSearch }: { search: string; setSearch: (value: string) => void }) {
  const kinds: MemoryRecord["kind"][] = ["working", "episodic", "project", "knowledge"];
  const records = demoMemory.filter((record) => `${record.title} ${record.detail} ${record.kind}`.toLowerCase().includes(search.toLowerCase()));
  return <div className="content-page"><PageHeader eyebrow="KNOWLEDGE / MEMORY" title="Memory" description="Scoped records with visible provenance. No live memory store is connected." />
    <div className="memory-toolbar"><label className="search-field"><Search size={14} /><input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Search memory records" /></label><span className="demo-inline">DEMO RECORDS</span></div>
    <div className="memory-groups">{kinds.map((kind) => {
      const group = records.filter((record) => record.kind === kind);
      return <section className="memory-group" key={kind}><div className="memory-group-title"><span>{kind.toUpperCase()} MEMORY</span><span>{group.length.toString().padStart(2, "0")}</span></div>
        {group.length ? group.map((record) => <MemoryRow record={record} key={record.id} />) : <div className="memory-empty">No records in this scope.</div>}
      </section>;
    })}</div>
    <div className="scope-note"><LockKeyhole size={15} /> Records are sample data; none are being written to a VEDA memory system.</div>
  </div>;
}

function MemoryRow({ record }: { record: MemoryRecord }) {
  return <article className="memory-row"><div className="memory-row-head"><strong>{record.title}</strong><time>{record.updatedAt}</time></div><p>{record.detail}</p><span>{record.provenance}</span></article>;
}

function ArtifactsView() {
  const [selectedId, setSelectedId] = useState(demoArtifacts[0]?.id ?? "");
  const artifact = demoArtifacts.find((item) => item.id === selectedId);
  return <div className="content-page"><PageHeader eyebrow="OUTPUTS / ARTIFACTS" title="Artifacts" description="Inspect generated outputs and their workspace references." />
    <div className="artifact-browser"><div className="artifact-list"><div className="block-kicker">FILES <span className="demo-inline">DEMO</span></div>
      {demoArtifacts.map((item) => <button key={item.id} className={`artifact-row${selectedId === item.id ? " selected" : ""}`} onClick={() => setSelectedId(item.id)}><FileText size={16} /><span><strong>{item.name}</strong><small>{item.path}</small></span><ChevronDown size={13} /></button>)}
      <div className="artifact-empty">Other artifacts will be listed when the backend is connected.</div>
    </div>
    {artifact ? <div className="artifact-preview"><div className="preview-toolbar"><span><FileText size={15} /> {artifact.name}</span><span>{artifact.type} <i /> {artifact.updatedAt}</span></div><pre>{artifact.preview}</pre><div className="preview-foot"><span>DEMO ARTIFACT</span><span>Read-only preview · No local file access</span></div></div> : <EmptyState title="Select an artifact" detail="Choose a file to inspect its preview." />}
    </div>
  </div>;
}

function SkillsView() {
  const skills = [
    { name: "list_files", description: "List entries in the authorized workspace.", access: "Workspace · bounded", state: "Python V1 tool" },
    { name: "read_text", description: "Read a bounded UTF-8 text file.", access: "Workspace · protected paths blocked", state: "Python V1 tool" },
    { name: "create_report", description: "Create a designated project report.", access: "Explicit write approval", state: "Python V1 tool" },
    { name: "web_search", description: "Search the web and collect source evidence.", access: "Network access", state: "Not connected" },
  ];
  return <div className="content-page"><PageHeader eyebrow="CAPABILITIES / REGISTRY" title="Skills" description="Registered capability boundaries, not an execution console." />
    <div className="skills-table"><div className="skills-header"><span>TOOL</span><span>CAPABILITY</span><span>ACCESS BOUNDARY</span><span>STATUS</span></div>
      {skills.map((skill) => <div className="skill-row" key={skill.name}><code>{skill.name}</code><span>{skill.description}</span><span>{skill.access}</span><span className={skill.state === "Not connected" ? "skill-offline" : "skill-available"}><i />{skill.state}</span></div>)}
    </div><div className="scope-note"><ShieldCheck size={15} /> Frontend controls do not invoke any tools. V1 tool permissions are enforced by the Python backend.</div>
  </div>;
}

function ActivityView({ events }: { events: AgentEvent[] }) {
  const [filter, setFilter] = useState("");
  const filtered = events.filter((event) => `${event.title} ${event.detail} ${event.kind}`.toLowerCase().includes(filter.toLowerCase()));
  return <div className="content-page"><PageHeader eyebrow="SYSTEM / EVENT LOG" title="Activity" description="Recorded events across demo tasks. Not a live event stream." />
    <div className="activity-toolbar"><span className="demo-inline">DEMO EVENTS</span><label className="search-field"><Search size={14} /><input value={filter} onChange={(event) => setFilter(event.target.value)} placeholder="Filter events" /></label></div>
    <div className="activity-log">{filtered.map((event) => <div className="activity-log-row" key={event.id}><time>{event.timestamp}</time><EventMarker kind={event.kind} /><div><strong>{event.title}</strong><p>{event.detail}</p></div><span className="event-kind-label">{event.kind}</span></div>)}</div>
    {!filtered.length && <EmptyState title="No matching activity" detail="Try a different filter." />}
    <div className="scope-note"><Activity size={15} /> Live activity will require the backend SSE connection.</div>
  </div>;
}

function SettingsView({ apiHealth }: { apiHealth: V1HealthResponse | null }) {
  return <div className="content-page"><PageHeader eyebrow="SYSTEM / CONFIGURATION" title="Settings" description="Connection state and frontend preferences." />
    <div className="settings-sheet">
      <section className="settings-group"><div className="settings-group-title"><span>BACKEND CONNECTION</span><span className="offline-label"><i /> {apiHealth ? "V1 API ONLINE" : "OFFLINE"}</span></div><div className="setting-row"><div><strong>Agent runtime</strong><p>{apiHealth ? "Command Center submits directly to the configured Python V1 runtime." : "Start the local Python V1 API to enable task execution."}</p></div><span className="setting-value">{apiHealth ? "Connected" : "Disconnected"}</span></div><div className="setting-row"><div><strong>Event stream</strong><p>Server-Sent Events are not yet available.</p></div><span className="setting-value">Disconnected</span></div><div className="setting-row"><div><strong>Write approval</strong><p>API startup configuration is fixed for this process; the browser cannot grant permission.</p></div><span className="setting-value">{apiHealth?.write_approval_enabled ? "Enabled at startup" : "Disabled"}</span></div></section>
      <section className="settings-group"><div className="settings-group-title">LOCAL EXPERIENCE</div><div className="setting-row"><div><strong>Task records</strong><p>New objectives are stored in this browser only.</p></div><span className="setting-value">Local storage</span></div><div className="setting-row"><div><strong>Sample data</strong><p>Demonstration tasks, records, sources and events are clearly labelled.</p></div><span className="setting-value">Enabled</span></div></section>
    </div>
  </div>;
}

export default App;
