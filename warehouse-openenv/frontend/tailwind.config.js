/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx,ts,tsx}"],
  theme: {
    extend: {
      colors: {
        bgPrimary: "var(--bg-primary)",
        bgSecondary: "var(--bg-secondary)",
        bgCard: "var(--bg-card)",
        accentCyan: "var(--accent-cyan)",
        accentGreen: "var(--accent-green)",
        accentOrange: "var(--accent-orange)",
        accentRed: "var(--accent-red)",
        accentPurple: "var(--accent-purple)",
        textPrimary: "var(--text-primary)",
        textMuted: "var(--text-muted)"
      },
      boxShadow: {
        cyanGlow: "var(--glow-cyan)"
      }
    }
  },
  plugins: []
};
