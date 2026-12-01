import { cp, mkdir } from "node:fs/promises";

await mkdir("dist/outputs", { recursive: true });
await mkdir("dist/data/processed", { recursive: true });
await cp("outputs/dashboard_data.json", "dist/outputs/dashboard_data.json");
await cp("outputs/model_results.json", "dist/outputs/model_results.json");
await cp("outputs/model_comparison.csv", "dist/outputs/model_comparison.csv");
await cp("outputs/robustness_checks.csv", "dist/outputs/robustness_checks.csv");
await cp("data/processed/signals.csv", "dist/data/processed/signals.csv");
