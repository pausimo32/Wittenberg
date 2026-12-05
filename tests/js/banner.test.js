/**
 * The synthetic-checkpoint banner's rules (`docs/05` §3, §4).
 *
 * Two of them are what this file exists for. The banner must never sit on top of the
 * navigation bar — it publishes its measured height into `--banner-h` and the stylesheet
 * makes room, so a banner that is present pushes the page down and a banner that has been
 * closed leaves no hole. And it must be closable without going away for good: the phrase
 * the run itself carries is what gets stored, so a different checkpoint brings the banner
 * back on its own.
 *
 * Run with `node --test "tests/js/*.test.js"` — the bare `tests/js/` form stopped working
 * at Node 24, which reads it as a module specifier rather than a directory.
 */
const test = require('node:test');
const assert = require('node:assert');
const banner = require('../../site/js/banner.js');

const SYNTH = 'Accuracy on SYNTH-2026-01 measures formula inversion, not plate physics.';

/**
 * The smallest DOM the banner touches, built here rather than pulled from a fixture: the
 * test states exactly which handful of DOM calls `mount` is allowed to depend on, and a
 * new one shows up as a missing method rather than as silence.
 */
function fakeDom({ navInBody = true } = {}) {
  const cssVars = {};

  function element(tag) {
    const el = {
      tagName: tag,
      children: [],
      attributes: {},
      listeners: {},
      parentNode: null,
      textContent: '',
      className: '',
      id: '',
      type: '',
      // Every banner is two lines of 13px text plus padding; the number only has to be
      // stable, since what is asserted is that it reaches `--banner-h` unchanged.
      offsetHeight: 52,
      setAttribute(name, value) { this.attributes[name] = value; },
      getAttribute(name) { return name in this.attributes ? this.attributes[name] : null; },
      addEventListener(type, fn) { (this.listeners[type] = this.listeners[type] || []).push(fn); },
      appendChild(child) { child.parentNode = this; this.children.push(child); return child; },
      removeChild(child) {
        this.children = this.children.filter((c) => c !== child);
        child.parentNode = null;
        return child;
      },
      insertBefore(child, ref) {
        const at = this.children.indexOf(ref);
        this.children.splice(at < 0 ? this.children.length : at, 0, child);
        child.parentNode = this;
        return child;
      },
      click() { (this.listeners.click || []).forEach((fn) => fn()); },
      get nextSibling() {
        if (!this.parentNode) return null;
        const at = this.parentNode.children.indexOf(this);
        return this.parentNode.children[at + 1] || null;
      },
    };
    return el;
  }

  const body = element('body');
  const nav = element('nav');
  nav.className = 'nav';
  const main = element('main');
  if (navInBody) body.appendChild(nav);
  body.appendChild(main);

  return {
    body,
    nav,
    documentElement: { style: { setProperty(name, value) { cssVars[name] = value; } } },
    createElement: element,
    querySelector: (sel) => (sel === 'nav.nav' && navInBody ? nav : null),
    cssVars,
  };
}

/** `sessionStorage`, minus the four methods the banner never calls. */
function fakeStorage(initial = {}) {
  const store = { ...initial };
  return {
    getItem: (k) => (k in store ? store[k] : null),
    setItem: (k, v) => { store[k] = String(v); },
    _store: store,
  };
}

const echo = (key, fallback) => fallback;

/** Find the banner among body's children without walking the whole tree. */
const barOf = (dom) => dom.body.children.find((c) => c.id === 'synthetic-banner') || null;

test('a run whose numbers may be quoted gets no banner', () => {
  assert.strictEqual(banner.shouldRender(null, null), false);
  assert.strictEqual(banner.shouldRender('', null), false);
});

test('a run that carries a phrase gets a banner until that phrase is dismissed', () => {
  assert.strictEqual(banner.shouldRender(SYNTH, null), true);
  assert.strictEqual(banner.shouldRender(SYNTH, SYNTH), false);
});

test('dismissing one checkpoint does not dismiss the next one', () => {
  assert.strictEqual(banner.shouldRender('a later run says something else', SYNTH), true);
});

test('the height the stylesheet reads is a whole number of pixels, or zero', () => {
  assert.strictEqual(banner.bannerHeight(52), '52px');
  assert.strictEqual(banner.bannerHeight(52.4), '53px');
  assert.strictEqual(banner.bannerHeight(0), '0px');
  assert.strictEqual(banner.bannerHeight(-1), '0px');
});

test('the banner lands after the nav and publishes its height, so it never covers it', () => {
  const dom = fakeDom();
  assert.strictEqual(banner.mount(dom, fakeStorage(), echo).show(SYNTH), true);

  assert.strictEqual(dom.body.children.indexOf(barOf(dom)), 1, 'the nav still comes first');
  assert.strictEqual(dom.cssVars['--banner-h'], '52px');
});

test('the server phrase is shown verbatim, next to a labelled close button', () => {
  const dom = fakeDom();
  banner.mount(dom, fakeStorage(), echo).show(SYNTH);
  const bar = barOf(dom);

  const detail = bar.children[0].children.find((c) => c.className === 'banner-detail');
  assert.strictEqual(detail.textContent, SYNTH);

  const close = bar.children.find((c) => c.className === 'banner-close');
  assert.strictEqual(close.tagName, 'button');
  assert.ok(close.getAttribute('aria-label'), 'the close button is named for a screen reader');
  assert.strictEqual(close.getAttribute('data-i18n-aria'), 'analyser.synthetic_banner_close');
});

test('closing removes the banner, gives back the space, and remembers the phrase', () => {
  const dom = fakeDom();
  const storage = fakeStorage();
  banner.mount(dom, storage, echo).show(SYNTH);

  barOf(dom).children.find((c) => c.className === 'banner-close').click();

  assert.strictEqual(barOf(dom), null);
  assert.strictEqual(dom.cssVars['--banner-h'], '0px', 'no hole is left where the banner was');
  assert.strictEqual(storage.getItem(banner.STORAGE_KEY), SYNTH);
});

test('a phrase dismissed earlier in the session does not come back on the next page', () => {
  const storage = fakeStorage({ [banner.STORAGE_KEY]: SYNTH });
  const dom = fakeDom();

  assert.strictEqual(banner.mount(dom, storage, echo).show(SYNTH), false);
  assert.strictEqual(barOf(dom), null);
  assert.strictEqual(dom.cssVars['--banner-h'], undefined, 'nothing shown, nothing reserved');
});

test('a storage that throws still shows the banner and still closes it', () => {
  const dom = fakeDom();
  const hostile = {
    getItem() { throw new Error('storage disabled'); },
    setItem() { throw new Error('storage disabled'); },
  };

  assert.strictEqual(banner.mount(dom, hostile, echo).show(SYNTH), true);
  barOf(dom).children.find((c) => c.className === 'banner-close').click();
  assert.strictEqual(barOf(dom), null);
});

test('a page without a nav still gets the banner', () => {
  const dom = fakeDom({ navInBody: false });
  assert.strictEqual(banner.mount(dom, fakeStorage(), echo).show(SYNTH), true);
  assert.ok(barOf(dom));
});
