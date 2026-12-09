import { readFileSync, writeFileSync } from 'node:fs';

const page = new URL('./index.html', import.meta.url);
const report = new URL('./training-results.json', import.meta.url);
const source = readFileSync(page, 'utf8');
const simulation = source.match(/<script id="simulation">([\s\S]*?)<\/script>/)[1];
// The trainer runs the same physics and inference code as the playable page.
const { STEP, DECISION_STEPS, POLICY_SIZE, ROUND_SECONDS, IDLE_INPUT, newRound,
  policyInput, movingTargetInput, advancePair, obstaclesFor, overlaps, clamp, wrap } = new Function(`${simulation}
    return { STEP, DECISION_STEPS, POLICY_SIZE, ROUND_SECONDS, IDLE_INPUT, newRound,
      policyInput, movingTargetInput, advancePair, obstaclesFor, overlaps, clamp, wrap };`)();

const phaseSettings = {
  stationary: { iterations: 45, population: 26, episodes: 10, horizon: 10, noise: 0.66 },
  pursuit: { iterations: 48, population: 26, episodes: 10, horizon: 16, noise: 0.34 },
  escape: { iterations: 55, population: 26, episodes: 10, horizon: ROUND_SECONDS, noise: 0.69 },
};
const trainingSeed = 20261205;
const emptyCourt = [];

function randomGenerator(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let mixed = Math.imul(state ^ (state >>> 15), state | 1);
    mixed ^= mixed + Math.imul(mixed ^ (mixed >>> 7), mixed | 61);
    return ((mixed ^ (mixed >>> 14)) >>> 0) / 4294967296;
  };
}

function normal(random) {
  return Math.sqrt(-2 * Math.log(Math.max(1e-9, random()))) * Math.cos(2 * Math.PI * random());
}

function sample(match, seed) {
  const random = randomGenerator(seed);
  const runnerX = 170 + 560 * random();
  const runnerY = 120 + 280 * random();
  const angle = 2 * Math.PI * random();
  const separation = 98 + 244 * random();
  const chaserX = clamp(runnerX + Math.cos(angle) * separation, 64, 836);
  const chaserY = clamp(runnerY + Math.sin(angle) * separation, 64, 456);
  const facingRunner = Math.atan2(runnerY - chaserY, runnerX - chaserX);
  const headingSpread = match === 'escape' ? 1.45 : Math.PI;
  return { runnerX, runnerY, chaserX, chaserY, runnerHeading: Math.PI * (2 * random() - 1),
    chaserHeading: wrap(facingRunner + headingSpread * (2 * random() - 1)), phase: Math.PI * 2 * random(),
    runnerPower: 0.67 + random() * 0.22 };
}

function play(match, trial, weights, frozenChaser) {
  const round = newRound(trial.arena ?? 'courtyard');
  Object.assign(round.runner, { x: trial.runnerX, y: trial.runnerY, heading: trial.runnerHeading });
  Object.assign(round.chaser, { x: trial.chaserX, y: trial.chaserY, heading: trial.chaserHeading });
  const chaseWeights = match === 'escape' ? frozenChaser : weights;
  const initialDistance = Math.hypot(round.runner.x - round.chaser.x, round.runner.y - round.chaser.y);
  let closest = initialDistance;
  let distanceSum = 0;
  let decisions = 0;
  const horizon = phaseSettings[match].horizon;
  let chaserInput = IDLE_INPUT;
  let runnerInput = IDLE_INPUT;
  for (let tick = 0; tick < Math.round(horizon / STEP) && !round.result; tick++) {
    const walls = round.id === 'courtyard' ? emptyCourt : obstaclesFor(round.id, round.elapsed);
    if (tick % DECISION_STEPS === 0) {
      const distance = Math.hypot(round.runner.x - round.chaser.x, round.runner.y - round.chaser.y);
      closest = Math.min(closest, distance);
      distanceSum += Math.min(1, distance / 260);
      decisions++;
      chaserInput = policyInput(chaseWeights, round.chaser, round.runner, walls);
      if (match === 'pursuit') runnerInput = movingTargetInput(round.runner, round.elapsed, trial.phase);
      if (match === 'escape' && weights) runnerInput = policyInput(weights, round.runner, round.chaser, walls);
    }
    advancePair(round, runnerInput, chaserInput, STEP, walls, match === 'pursuit' ? trial.runnerPower : 1);
  }

  const tagged = round.result === 'tagged';
  const time = Math.min(round.elapsed, horizon);
  const progress = 1 - closest / Math.max(initialDistance, 1);
  const averageDistance = distanceSum / decisions;
  const score = match === 'escape'
    ? (!tagged ? 7 : 0) + 5 * time / horizon + 1.35 * averageDistance - 0.75 * round.runner.falls
    : (tagged ? 10 + 5 * (1 - time / horizon) : 0) + 1.8 * progress + 0.95 * (1 - averageDistance) - 0.6 * round.chaser.falls;
  return { score, tagged, time, chaserFalls: round.chaser.falls, runnerFalls: round.runner.falls };
}

function evaluate(match, trials, weights, frozenChaser) {
  let score = 0, tags = 0, timeToTag = 0, chaserFalls = 0, runnerFalls = 0;
  for (const trial of trials) {
    const result = play(match, trial, weights, frozenChaser);
    score += result.score;
    if (result.tagged) { tags++; timeToTag += result.time; }
    chaserFalls += result.chaserFalls;
    runnerFalls += result.runnerFalls;
  }
  const n = trials.length;
  return { episodes: n, tags, tagRate: tags / n, meanTimeToTagSeconds: tags ? timeToTag / tags : null,
    chaserFallsPerRound: chaserFalls / n, runnerFallsPerRound: runnerFalls / n, score: score / n };
}

function trialsFor(match, firstSeed, count) {
  return Array.from({ length: count }, (_, index) => sample(match, firstSeed + index * 19));
}

function transferTrials(arena, match, firstSeed, count) {
  const walls = obstaclesFor(arena, 0);
  return trialsFor(match, firstSeed, count * 4).filter(trial => walls.every(wall =>
    !overlaps(trial.chaserX, trial.chaserY, wall, 20) && !overlaps(trial.runnerX, trial.runnerY, wall, 20)))
    .slice(0, count).map(trial => ({ ...trial, arena }));
}

function fit(match, start, seed, frozenChaser) {
  const { iterations, population, episodes, noise } = phaseSettings[match];
  const random = randomGenerator(seed);
  const validation = trialsFor(match, seed + 700000, 26);
  const eliteCount = 5;
  let mean = [...start];
  let spread = Array(POLICY_SIZE).fill(noise);
  let best = [...start];
  let bestValidation = evaluate(match, validation, best, frozenChaser);
  let midpoint = [...best];

  for (let generation = 0; generation < iterations; generation++) {
    const episodesThisRun = trialsFor(match, seed + 1000 + generation * 241, episodes);
    const candidates = [mean, best];
    while (candidates.length < population) {
      candidates.push(mean.map((value, i) => clamp(value + normal(random) * spread[i], -8, 8)));
    }
    const ranked = candidates.map(weights => ({ weights, score: evaluate(match, episodesThisRun, weights, frozenChaser).score }));
    ranked.sort((a, b) => b.score - a.score);
    const elite = ranked.slice(0, eliteCount);
    const eliteMean = mean.map((_, i) => elite.reduce((sum, item) => sum + item.weights[i], 0) / eliteCount);
    spread = spread.map((previous, i) => {
      const variance = elite.reduce((sum, item) => sum + (item.weights[i] - eliteMean[i]) ** 2, 0) / eliteCount;
      return Math.max(0.072, previous * 0.76 + Math.sqrt(variance) * 0.24);
    });
    mean = mean.map((value, i) => value * 0.20 + eliteMean[i] * 0.80);

    if (generation % 3 === 0 || generation === iterations - 1) {
      for (const candidate of [ranked[0].weights, mean]) {
        const stats = evaluate(match, validation, candidate, frozenChaser);
        if (stats.score > bestValidation.score) { best = [...candidate]; bestValidation = stats; }
      }
    }
    if (generation === Math.floor(iterations / 2)) midpoint = [...best];
    if ((generation + 1) % 10 === 0 || generation === iterations - 1) {
      console.log(`${match} ${generation + 1}/${iterations}: ${bestValidation.tags}/${validation.length} tags on validation; score ${bestValidation.score.toFixed(2)}`);
    }
  }
  return { best, midpoint };
}

const initializer = randomGenerator(trainingSeed);
const [untrainedChaser, untrainedRunner] = Array.from({ length: 2 }, () => Array.from({ length: POLICY_SIZE }, () => normal(initializer) * 0.16));
const stationary = fit('stationary', untrainedChaser, trainingSeed + 24000);
const pursuit = fit('pursuit', stationary.best, trainingSeed + 72000);
const escape = fit('escape', untrainedRunner, trainingSeed + 124000, pursuit.best);

const policies = { untrained: untrainedChaser, stationary: stationary.best, pursuit: pursuit.best, runner: escape.best };
const heldOut = {
  stationary: trialsFor('stationary', 89000017, 80), pursuit: trialsFor('pursuit', 89020017, 80),
  escape: trialsFor('escape', 89061017, 80),
};
const results = {
  seed: trainingSeed,
  method: 'Cross-entropy reinforcement learning via episodic policy search. Validation and final holdout seeds are separate from training.',
  trainingArena: 'Courtyard', decisionsPerSecond: 1 / STEP / DECISION_STEPS,
  horizonsSeconds: { stationary: phaseSettings.stationary.horizon, pursuit: phaseSettings.pursuit.horizon, escape: ROUND_SECONDS },
  chaser: Object.fromEntries(['untrained', 'stationary', 'pursuit'].map(checkpoint => [checkpoint, {
    stationaryTarget: evaluate('stationary', heldOut.stationary, policies[checkpoint]),
    movingTarget: evaluate('pursuit', heldOut.pursuit, policies[checkpoint]),
  }])),
  runner: {
    idle: evaluate('escape', heldOut.escape, null, policies.pursuit),
    untrained: evaluate('escape', heldOut.escape, untrainedRunner, policies.pursuit),
    learned: evaluate('escape', heldOut.escape, policies.runner, policies.pursuit),
  },
  transferWithoutRetraining: Object.fromEntries(['maze', 'obstacles'].map((arena, index) => {
    const starts = transferTrials(arena, 'escape', 89100117 + index * 2701, 40);
    if (starts.length < 40) throw new Error(`Insufficient unobstructed starts in ${arena}.`);
    return [arena, { idle: evaluate('escape', starts, null, policies.pursuit),
      learned: evaluate('escape', starts, policies.runner, policies.pursuit) }];
  })),
  checkpoints: { ...policies, midwayStationary: stationary.midpoint, midwayPursuit: pursuit.midpoint, midwayRunner: escape.midpoint },
};
writeFileSync(report, `${JSON.stringify(results, null, 2)}\n`);
const currentPage = readFileSync(page, 'utf8');
const embedded = /(<script id="trained-policies" type="application\/json">)[\s\S]*?(<\/script>)/;
if (!embedded.test(currentPage)) throw new Error('The policy element is missing from the playable page.');
writeFileSync(page, currentPage.replace(embedded, (_, start, end) => `${start}${JSON.stringify(policies)}${end}`));
console.log(JSON.stringify({ chaser: results.chaser, runner: results.runner, transfer: results.transferWithoutRetraining }, null, 2));
