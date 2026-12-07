// The S1 client, as it was: one import path for everything under `lib/api/`.
//
// The client is now four modules — `api/http.js` (the transport and the three rules
// it enforces), `api/routes.js` (one function per `Route` variant), `api/format.js`
// and `api/feed.js`. This file is the aliasing layer, and it exists for two
// reasons: the views that already import from here keep working, and the names they
// use (`promotions`, `approve`, `engage`) read as acts rather than as route
// variants, which is the right register for a view.
//
// One export deliberately did not survive: the bare `post`. `mutate` is the only
// POST path out of this client, because a caller that could reach `post` could
// forget an idempotency key, and a double-clicked approve button must not approve
// twice.

export {
  ApiError,
  token,
  setToken,
  idempotencyKey,
  request,
  get,
  del,
  mutate,
  onMutation,
  announceSession,
} from './api/http.js'

export { short, pct, money, ms, ts, dwell } from './api/format.js'
export { subscribe, WINDOW } from './api/feed.js'

export {
  health,
  openApi,
  getLineage,
  getUnit,
  getPromotion,
  getExperiment,
  me,
  queryEvents,
  submitExperiment,
  setBudget,
  drainMember,
  setAutoIncorporate,
  pauseExperiment,
  resumeExperiment,
  cancelExperiment,
} from './api/routes.js'

// The acts, under the names the views call them by.
export {
  listDeployments as deployments,
  deploymentMembers as members,
  deploymentFunctions as functions,
  listPromotions as promotions,
  getPolicy as policy,
  listBudgets as budgets,
  listJobs as jobs,
  listExperiments as experiments,
  listKillSwitches as killswitches,
  approvePromotion as approve,
  rejectPromotion as reject,
  putPolicy as issuePolicy,
  engageKillSwitch as engage,
  releaseKillSwitch as release,
} from './api/routes.js'
