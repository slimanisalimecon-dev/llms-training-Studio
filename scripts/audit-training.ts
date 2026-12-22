import fs from 'node:fs';
import { auditTrainingRun } from '../server/trainingAuditor.ts';

function readArg(flag: string): string | undefined {
  const idx = process.argv.indexOf(flag);
  if (idx !== -1 && idx + 1 < process.argv.length) {
    return process.argv[idx + 1];
  }
  return undefined;
}

function main() {
  const statePath = readArg('--trainer-state');
  const manifestPath = readArg('--manifest');
  const adapterConfigPath = readArg('--adapter-config');
  const weightsPath = readArg('--weights');
  const expectedRank = readArg('--expected-rank');
  const asJson = process.argv.includes('--json');

  if (!statePath && !manifestPath && !weightsPath) {
    console.log(
      'Unsloth Cloud Studio — Training Integrity & Efficiency Auditor\n' +
        'Usage:\n' +
        '  npm run audit:training -- --trainer-state <trainer_state.json> [--manifest <artifact_manifest.json>] [--adapter-config <adapter_config.json>] [--weights <lora_weights.k3l|adapter_model.safetensors>] [--expected-rank <N>] [--json]'
    );
    process.exit(0);
  }

  const report = auditTrainingRun({
    provenance: 'External Deliverable Audit',
    expectedLoraRank: expectedRank ? Number(expectedRank) : undefined,
    trainerStateJson: statePath && fs.existsSync(statePath) ? fs.readFileSync(statePath, 'utf8') : undefined,
    artifactManifestJson:
      manifestPath && fs.existsSync(manifestPath) ? fs.readFileSync(manifestPath, 'utf8') : undefined,
    adapterConfigJson:
      adapterConfigPath && fs.existsSync(adapterConfigPath)
        ? fs.readFileSync(adapterConfigPath, 'utf8')
        : undefined,
    artifactFilePath: weightsPath,
  });

  if (asJson) {
    console.log(JSON.stringify(report, null, 2));
  } else {
    console.log(`=== Training Integrity & Efficiency Audit Certificate ===`);
    console.log(`Audit ID         : ${report.auditId}`);
    console.log(`Verdict          : ${report.verdict}`);
    console.log(`Efficiency Score : ${report.efficiencyScore}/100 (Grade ${report.efficiencyGrade})`);
    console.log(`Fraud Risk       : ${report.fraudRiskScore}/100 (${report.fraudRiskLevel})`);
    console.log(`SHA-256 Seal     : ${report.auditSealSha256}`);
    console.log(`Checks:`);
    for (const c of report.checks) {
      console.log(`  [${c.status.toUpperCase()}] ${c.title}: ${c.detail}`);
    }
  }

  process.exit(report.verdict === 'REJECTED_SUSPICIOUS_OR_FAKE' ? 2 : 0);
}

main();
