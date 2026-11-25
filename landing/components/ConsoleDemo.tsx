"use client";

import { useEffect, useState } from "react";
import { motion, AnimatePresence, useReducedMotion } from "framer-motion";

/* Modeled on the real operator console (web/index.html): 72/28 stream+sidebar,
   HUD "<fps> fps · <N> tracked", incident queue rows "Student #id · STATE ·
   reason · risk X.X" with a risk bar + Verify/Dismiss, count pills, and the
   calibration sliders alpha_gain / beta_decay / tau_prox. */

const STATE_COLOR: Record<string, string> = {
  NORMAL: "var(--state-normal)",
  REVIEW: "var(--state-review)",
  CHEATING_RISK: "var(--state-risk)",
};

const STATE_LABEL: Record<string, string> = {
  NORMAL: "NORMAL",
  REVIEW: "REVIEW",
  CHEATING_RISK: "CHEATING RISK",
};

type Row = {
  id: number;
  seat: string;
  state: keyof typeof STATE_COLOR;
  reason?: string;
  risk: number;
  acked?: boolean;
};

// phase: 0 calm · 1 detect+review · 2 risk · 3 proctor reviews
function rowsForPhase(phase: number): Row[] {
  const base: Row[] = [
    { id: 7, seat: "A-02", state: "NORMAL", risk: 12 },
    { id: 14, seat: "B-04", state: "NORMAL", risk: 21 },
  ];
  if (phase === 0) return base;
  if (phase === 1)
    return [
      { id: 23, seat: "D-11", state: "REVIEW", reason: "LOOKING AROUND", risk: 47 },
      ...base,
    ];
  if (phase === 2)
    return [
      { id: 23, seat: "D-11", state: "CHEATING_RISK", reason: "PHONE NEARBY", risk: 83 },
      ...base,
    ];
  return [
    { id: 23, seat: "D-11", state: "CHEATING_RISK", reason: "PHONE NEARBY", risk: 83, acked: true },
    ...base,
  ];
}

const PHASE_META = [
  { ladder: 0, fps: 29.8, tracked: 18 },
  { ladder: 1, fps: 30.1, tracked: 18 },
  { ladder: 2, fps: 29.6, tracked: 18 },
  { ladder: 2, fps: 30.0, tracked: 18 },
];

export function ConsoleDemo() {
  const reduce = useReducedMotion();
  const [phase, setPhase] = useState(reduce ? 2 : 0);

  useEffect(() => {
    if (reduce) return;
    const id = setInterval(() => setPhase((p) => (p + 1) % 4), 2300);
    return () => clearInterval(id);
  }, [reduce]);

  const rows = rowsForPhase(phase);
  const meta = PHASE_META[phase];
  const counts = {
    normal: rows.filter((r) => r.state === "NORMAL").length,
    review: rows.filter((r) => r.state === "REVIEW").length,
    cheating: rows.filter((r) => r.state === "CHEATING_RISK").length,
  };
  const deviceVisible = phase >= 1;
  const deviceRisk = phase >= 2;

  return (
    <div className="relative w-full">
      {/* ambient glow */}
      <div
        aria-hidden
        className="absolute -inset-10 -z-10 rounded-[40px] opacity-60 blur-3xl"
        style={{
          background:
            "radial-gradient(60% 50% at 50% 0%, rgba(45,91,255,0.18), transparent 70%)",
        }}
      />

      <div className="overflow-hidden rounded-2xl border border-hairline bg-surface shadow-card">
        {/* window chrome */}
        <div className="flex items-center gap-2 border-b border-hairline bg-white/[0.02] px-4 py-3">
          <span className="h-3 w-3 rounded-full bg-white/15" />
          <span className="h-3 w-3 rounded-full bg-white/15" />
          <span className="h-3 w-3 rounded-full bg-white/15" />
          <span className="ml-3 font-mono text-[0.7rem] tracking-wide text-muted">
            operator console ·{" "}
            <code className="text-cobalt-soft">--web</code>
          </span>
          <span className="ml-auto flex items-center gap-1.5 font-mono text-[0.65rem] text-state-normal">
            <span className="h-1.5 w-1.5 animate-ladder-pulse rounded-full bg-state-normal" />
            LIVE
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-[1fr_280px]">
          {/* ---- stream stage ---- */}
          <div className="relative aspect-[16/10] overflow-hidden bg-[#0a0a0c] md:aspect-auto">
            <AnnotatedFeed
              deviceVisible={deviceVisible}
              deviceRisk={deviceRisk}
              reduce={!!reduce}
            />

            {/* HUD */}
            <div className="absolute left-3 top-3 rounded-lg border border-hairline bg-ink/70 px-3 py-2 font-mono text-[0.65rem] text-muted backdrop-blur-sm">
              <div>
                <span className="text-chalk">{meta.fps.toFixed(1)}</span> fps ·{" "}
                <span className="text-chalk">{meta.tracked}</span> tracked
              </div>
              <div>
                source: <span className="text-chalk">cctv · rtsp</span>
              </div>
            </div>
          </div>

          {/* ---- sidebar: incident queue ---- */}
          <aside className="flex flex-col border-t border-hairline md:border-l md:border-t-0">
            <div className="flex items-center justify-between px-4 pb-2 pt-4">
              <h3 className="font-mono text-[0.65rem] uppercase tracking-[0.16em] text-muted">
                Incident queue
              </h3>
            </div>
            <div className="flex gap-1.5 px-4 pb-3 font-mono text-[0.6rem]">
              <CountPill label="normal" n={counts.normal} color="var(--state-normal)" />
              <CountPill label="review" n={counts.review} color="var(--state-review)" />
              <CountPill label="risk" n={counts.cheating} color="var(--state-risk)" />
            </div>

            <div className="min-h-[188px] flex-1 space-y-1.5 px-3 pb-3">
              <AnimatePresence initial={false} mode="popLayout">
                {rows.map((r) => (
                  <QueueRow key={r.id} row={r} reduce={!!reduce} />
                ))}
              </AnimatePresence>
            </div>

            {/* calibration */}
            <div className="space-y-3 border-t border-hairline px-4 py-4">
              <Slider label="alpha_gain" value={22.5} min={1} max={80} />
              <Slider label="beta_decay" value={6.0} min={0.5} max={40} />
              <Slider label="tau_prox" value={1.35} min={0.1} max={5} />
            </div>
          </aside>
        </div>
      </div>
    </div>
  );
}

function AnnotatedFeed({
  deviceVisible,
  deviceRisk,
  reduce,
}: {
  deviceVisible: boolean;
  deviceRisk: boolean;
  reduce: boolean;
}) {
  const boxColor = deviceRisk ? "var(--state-risk)" : "var(--state-review)";

  return (
    <svg
      viewBox="0 0 400 250"
      className="h-full w-full"
      preserveAspectRatio="xMidYMid slice"
      role="img"
      aria-label="Annotated exam-hall feed with device-detection overlays"
    >
      <defs>
        <radialGradient id="room" cx="50%" cy="20%" r="90%">
          <stop offset="0%" stopColor="#15161b" />
          <stop offset="100%" stopColor="#09090b" />
        </radialGradient>
      </defs>
      <rect width="400" height="250" fill="url(#room)" />

      {/* perspective floor lines */}
      <g stroke="rgba(255,255,255,0.05)" strokeWidth="1">
        <path d="M0 175 L400 175" />
        <path d="M60 250 L150 160" />
        <path d="M200 250 L200 160" />
        <path d="M340 250 L250 160" />
      </g>

      {/* student desks (seen from front) */}
      <Student x={54} y={96} />
      <Student x={168} y={88} />
      <Student x={286} y={96} />
      <Student x={116} y={150} />
      <Student x={246} y={150} flagged={deviceVisible} />

      {/* tracked box on a calm student */}
      <Bbox x={150} y={74} w={60} h={74} color="rgba(45,91,255,0.7)" label="student" conf="" reduce={reduce} />

      {/* the flagged student + device */}
      {deviceVisible && (
        <>
          <Bbox
            x={222}
            y={128}
            w={64}
            h={86}
            color={boxColor}
            label={deviceRisk ? "student" : "student"}
            conf=""
            reduce={reduce}
          />
          <Bbox
            x={236}
            y={168}
            w={30}
            h={18}
            color={boxColor}
            label="phone"
            conf={deviceRisk ? "0.94" : "0.88"}
            reduce={reduce}
          />
        </>
      )}
    </svg>
  );
}

function Student({ x, y, flagged }: { x: number; y: number; flagged?: boolean }) {
  const c = flagged ? "rgba(245,245,247,0.5)" : "rgba(245,245,247,0.32)";
  return (
    <g>
      <circle cx={x} cy={y} r={11} fill={c} />
      <path
        d={`M${x - 20} ${y + 56} q20 -34 20 -34 q0 0 20 34 Z`}
        fill={c}
      />
      {/* desk */}
      <rect
        x={x - 30}
        y={y + 54}
        width={60}
        height={7}
        rx={2}
        fill="rgba(255,255,255,0.06)"
      />
    </g>
  );
}

function Bbox({
  x,
  y,
  w,
  h,
  color,
  label,
  conf,
  reduce,
}: {
  x: number;
  y: number;
  w: number;
  h: number;
  color: string;
  label: string;
  conf: string;
  reduce: boolean;
}) {
  // Plain SVG rect; pathLength normalizes perimeter to 1 so a dash-offset
  // keyframe draws the box on. (Avoids framer-motion's over-complex SVG types.)
  return (
    <g>
      <rect
        x={x}
        y={y}
        width={w}
        height={h}
        rx={3}
        fill="none"
        stroke={color}
        strokeWidth={1.75}
        pathLength={1}
        className={reduce ? undefined : "animate-box-draw"}
      />
      <rect
        x={x}
        y={y - 13}
        width={label.length * 6 + (conf ? 26 : 10)}
        height={13}
        fill={color}
        rx={2}
      />
      <text
        x={x + 4}
        y={y - 3.5}
        fontSize="8.5"
        fontFamily="var(--font-mono), monospace"
        fill="#0a0a0c"
        fontWeight="700"
      >
        {label}
        {conf ? ` ${conf}` : ""}
      </text>
    </g>
  );
}

function CountPill({ label, n, color }: { label: string; n: number; color: string }) {
  return (
    <span className="flex items-center gap-1 rounded-full border border-hairline bg-white/[0.02] px-2 py-1 text-muted">
      <span className="h-1.5 w-1.5 rounded-full" style={{ backgroundColor: color }} />
      {label} <b className="text-chalk">{n}</b>
    </span>
  );
}

function QueueRow({ row, reduce }: { row: Row; reduce: boolean }) {
  const color = STATE_COLOR[row.state];
  return (
    <motion.div
      layout={!reduce}
      initial={reduce ? false : { opacity: 0, x: 24 }}
      animate={{ opacity: row.acked ? 0.4 : 1, x: 0 }}
      exit={reduce ? undefined : { opacity: 0, x: 24 }}
      transition={{ duration: 0.4, ease: [0.22, 1, 0.36, 1] }}
      className="rounded-lg border border-hairline bg-white/[0.02] p-2.5"
    >
      <div className="flex items-center gap-2">
        <span className="h-2 w-2 shrink-0 rounded-full" style={{ backgroundColor: color }} />
        <span className="font-mono text-[0.7rem] font-semibold text-chalk">
          Student #{row.id}
        </span>
        <span className="font-mono text-[0.6rem] text-muted">seat {row.seat}</span>
        <span className="ml-auto font-mono text-[0.6rem] text-muted">
          risk {row.risk.toFixed(1)}
        </span>
      </div>
      <div className="mt-1 flex items-center gap-1.5 font-mono text-[0.55rem] uppercase tracking-wide">
        <span style={{ color }}>{STATE_LABEL[row.state]}</span>
        {row.reason && <span className="text-muted">· {row.reason}</span>}
      </div>
      <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-black/40">
        <motion.div
          className="h-full rounded-full"
          style={{ backgroundColor: color }}
          initial={reduce ? false : { width: 0 }}
          animate={{ width: `${row.risk}%` }}
          transition={{ duration: 0.6, ease: "easeOut" }}
        />
      </div>
      {row.state !== "NORMAL" && (
        <div className="mt-2 flex gap-1.5">
          <span
            className="rounded border px-2 py-0.5 font-mono text-[0.55rem] uppercase"
            style={{ borderColor: color, color }}
          >
            {row.acked ? "Reviewed" : "Verify"}
          </span>
          <span className="rounded border border-hairline px-2 py-0.5 font-mono text-[0.55rem] uppercase text-muted">
            Dismiss
          </span>
        </div>
      )}
    </motion.div>
  );
}

function Slider({
  label,
  value,
  min,
  max,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
}) {
  const pct = ((value - min) / (max - min)) * 100;
  return (
    <div>
      <div className="flex items-center justify-between font-mono text-[0.6rem] text-muted">
        <span>{label}</span>
        <b className="text-chalk">{value.toFixed(2)}</b>
      </div>
      <div className="mt-1.5 h-1 rounded-full bg-black/40">
        <div className="relative h-full rounded-full bg-cobalt/70" style={{ width: `${pct}%` }}>
          <span className="absolute -right-1 -top-1 h-3 w-3 rounded-full border-2 border-cobalt bg-ink" />
        </div>
      </div>
    </div>
  );
}
