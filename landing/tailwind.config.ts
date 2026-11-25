import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        ink: "var(--ink)",
        surface: "var(--surface)",
        "surface-2": "var(--surface-2)",
        chalk: "var(--chalk)",
        cobalt: "var(--cobalt)",
        "cobalt-soft": "var(--cobalt-soft)",
        slate: "var(--slate)",
        silver: "var(--silver)",
        muted: "var(--muted)",
        state: {
          normal: "var(--state-normal)",
          review: "var(--state-review)",
          risk: "var(--state-risk)",
        },
      },
      borderColor: {
        hairline: "var(--hairline)",
      },
      fontFamily: {
        serif: ["var(--font-fraunces)", "Georgia", "serif"],
        sans: ["var(--font-inter)", "system-ui", "sans-serif"],
        mono: ["var(--font-mono)", "ui-monospace", "monospace"],
      },
      fontSize: {
        display: ["clamp(3rem, 7vw, 6.5rem)", { lineHeight: "0.98", letterSpacing: "-0.03em" }],
        h1: ["clamp(2.25rem, 5vw, 4rem)", { lineHeight: "1.03", letterSpacing: "-0.025em" }],
        h2: ["clamp(1.75rem, 3.6vw, 3rem)", { lineHeight: "1.08", letterSpacing: "-0.02em" }],
        h3: ["clamp(1.3rem, 2.2vw, 1.75rem)", { lineHeight: "1.15", letterSpacing: "-0.015em" }],
        h4: ["1.125rem", { lineHeight: "1.3", letterSpacing: "-0.01em" }],
        body: ["1.0625rem", { lineHeight: "1.65" }],
        caption: ["0.875rem", { lineHeight: "1.5" }],
        "mono-label": ["0.75rem", { lineHeight: "1", letterSpacing: "0.18em" }],
      },
      maxWidth: {
        container: "1200px",
        prose: "720px",
      },
      boxShadow: {
        glow: "0 0 80px -20px rgba(45, 91, 255, 0.45)",
        "glow-soft": "0 0 120px -40px rgba(45, 91, 255, 0.3)",
        card: "0 1px 0 0 var(--hairline), 0 24px 60px -30px rgba(0,0,0,0.8)",
      },
      keyframes: {
        "ladder-pulse": {
          "0%, 100%": { opacity: "1", transform: "scale(1)" },
          "50%": { opacity: "0.6", transform: "scale(0.9)" },
        },
      },
      animation: {
        "ladder-pulse": "ladder-pulse 1.8s ease-in-out infinite",
      },
    },
  },
  plugins: [],
};

export default config;
