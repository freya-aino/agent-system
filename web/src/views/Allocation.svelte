<script>
  // Allocation: shares, states and the capacity *bounds*.
  //
  // Saving produces a new signed DeploymentPolicy that each instance pulls on its
  // next feed interval. This page therefore shows three things a console that
  // called production would not need: the diff against what is in force, who signed
  // it, and which instances have actually picked it up.
  //
  // The capacity controller itself is not editable here. It is a closed loop inside
  // each deployment; what a human sets are its bounds, and an operator fighting a
  // controller at a 30-second round trip would lose.
  //
  // The form is `Draft.svelte` and not this file's slot body, for a reason worth
  // reading before moving it back: see that component's own note.
  import Fetch from '../lib/Fetch.svelte'
  import Draft from './Draft.svelte'
  import { policy } from '../lib/api.js'
</script>

<h2>Allocation</h2>

<Fetch load={policy} every={20000} let:data let:refresh>
  <Draft {data} {refresh} />
</Fetch>
