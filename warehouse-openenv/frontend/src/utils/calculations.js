export function efficiencyLabel(score) {
  if (score > 15) return { label: "EXCELLENT", color: "var(--accent-green)" };
  if (score >= 10) return { label: "GOOD", color: "var(--accent-cyan)" };
  return { label: "NEEDS IMPROVEMENT", color: "var(--accent-orange)" };
}

export function completionPct(summary) {
  if (!summary?.total_packages) return 0;
  return (summary.delivered / summary.total_packages) * 100;
}
