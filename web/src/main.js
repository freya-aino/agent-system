// The design system loads before the app, so the first paint already has the
// scale, the colour roles and the browser surfaces rather than acquiring them.
import './lib/tokens.css'
import App from './App.svelte'

const app = new App({ target: document.getElementById('app') })
export default app
