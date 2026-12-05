/**
 * The site is trilingual (ADR 0007): French by default, with a ca/es/fr switcher. Two ways
 * for that to break silently, both of which this repository has already shipped:
 *
 * - a string written straight into the HTML, with no `data-i18n`, stays French whatever the
 *   switcher says. `apropos.html` carried its whole body that way;
 * - a key present in one language and missing in another falls back to French without a
 *   sound, so the gap is invisible to anyone not reading that language.
 *
 * Run with `node --test "tests/js/*.test.js"`.
 */
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');

const SITE = path.join(__dirname, '../../site');
const PAGES = ['index.html', 'analyseur.html', 'experience.html', 'donnees.html', 'apropos.html'];
const LANGS = ['fr', 'es', 'ca'];

/**
 * The key set of each language, read from the source. `i18n.js` is a browser IIFE that does
 * not expose its table, and the key set is a property of the file, not of the running engine.
 */
function keysByLang() {
  const src = fs.readFileSync(path.join(SITE, 'js/i18n.js'), 'utf8');
  const starts = LANGS.map((lang) => {
    const at = src.search(new RegExp(`^\\s{4}${lang}: \\{`, 'm'));
    assert.ok(at >= 0, `no ${lang} block in i18n.js`);
    return at;
  });
  const end = src.indexOf('ENGINE');
  const out = {};
  LANGS.forEach((lang, i) => {
    const order = [...starts].sort((a, b) => a - b);
    const from = starts[i];
    const to = order.find((s) => s > from) || end;
    const block = src.slice(from, to);
    out[lang] = new Map();
    for (const m of block.matchAll(/^\s*(['"])([\w.]+)\1\s*:\s*(['"])((?:\\.|(?!\3).)*)\3/gm)) {
      out[lang].set(m[2], m[4]);
    }
  });
  return out;
}

/** Tags whose content is never shown as text. */
const SKIP = new Set(['script', 'style']);
const VOID = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr']);
const I18N_ATTR = { 'aria-label': 'data-i18n-aria', alt: 'data-i18n-alt', title: 'data-i18n-title', placeholder: 'data-i18n-placeholder' };

/**
 * Text that is the same in every language, and so needs no key: the brand, a proper name, an
 * architecture name, and the placeholder the analyser overwrites with the file's own name.
 * Adding to this list is a claim that the string is not language; keep it that short.
 */
const LANGUAGE_FREE = new Set(['Wittenberg', 'Ernst F. F. Chladni', 'CNN', 'image.jpg', 'Grad-CAM']);

function decode(s) {
  return s.replace(/&nbsp;/g, ' ').replace(/&amp;/g, '&').replace(/&[a-z]+;/g, ' ');
}

/**
 * Every piece of visible text, and every translatable attribute, in a page that no
 * `data-i18n*` attribute covers. A small tag scanner rather than a DOM: the pages are
 * hand-written, and the property checked is lexical — is there an attribute on this element
 * or on an ancestor.
 */
function uncovered(html) {
  const found = [];
  const stack = []; // { tag, covered, skip }
  const re = /<!--[\s\S]*?-->|<![^>]*>|<(\/?)([a-zA-Z][\w-]*)((?:[^>"']|"[^"]*"|'[^']*')*)>|([^<]+)/g;
  let m;
  while ((m = re.exec(html))) {
    const top = stack[stack.length - 1] || { covered: false, skip: false };
    if (m[4] !== undefined) {
      const text = decode(m[4]).replace(/\s+/g, ' ').trim();
      if (!top.skip && !top.covered && /[A-Za-zÀ-ÿ]{3}/.test(text) && !LANGUAGE_FREE.has(text)) {
        found.push(`text "${text.slice(0, 70)}"`);
      }
      continue;
    }
    if (!m[2]) continue; // comment
    const tag = m[2].toLowerCase();
    if (m[1]) {
      while (stack.length && stack.pop().tag !== tag);
      continue;
    }
    const attrs = {};
    for (const a of m[3].matchAll(/([\w-]+)\s*=\s*("([^"]*)"|'([^']*)')/g)) attrs[a[1]] = a[3] ?? a[4];
    const covered = top.covered || 'data-i18n' in attrs || 'data-i18n-html' in attrs;
    for (const [attr, keyAttr] of Object.entries(I18N_ATTR)) {
      const v = attrs[attr];
      if (v && /[A-Za-zÀ-ÿ]{3}/.test(v) && !(keyAttr in attrs) && !top.skip) found.push(`@${attr} "${v}" on <${tag}>`);
    }
    if (tag === 'title' && !('data-i18n' in attrs)) found.push('<title> has no data-i18n');
    const selfClosing = /\/\s*$/.test(m[3]);
    if (!VOID.has(tag) && !selfClosing) stack.push({ tag, covered, skip: top.skip || SKIP.has(tag) });
  }
  return found;
}

test('every language carries exactly the same keys', () => {
  const k = keysByLang();
  for (const lang of ['es', 'ca']) {
    const missing = [...k.fr.keys()].filter((key) => !k[lang].has(key));
    const extra = [...k[lang].keys()].filter((key) => !k.fr.has(key));
    assert.deepStrictEqual(missing, [], `keys missing from ${lang}`);
    assert.deepStrictEqual(extra, [], `keys in ${lang} that French does not have`);
  }
});

test('every key a page asks for exists', () => {
  const fr = keysByLang().fr;
  for (const page of PAGES) {
    const html = fs.readFileSync(path.join(SITE, page), 'utf8');
    // A key built in a JS template (`${complexKey}`) is chosen at run time; only literal keys
    // can be checked here.
    const asked = [...html.matchAll(/data-i18n(?:-html|-aria|-alt|-title|-placeholder)?="([^"]+)"/g)]
      .map((m) => m[1])
      .filter((key) => !key.includes('${'));
    const unknown = asked.filter((key) => !fr.has(key));
    assert.deepStrictEqual(unknown, [], `${page} asks for keys i18n.js does not define`);
  }
});

test('no page shows a string that the language switcher cannot reach', () => {
  for (const page of PAGES) {
    const html = fs.readFileSync(path.join(SITE, page), 'utf8');
    assert.deepStrictEqual(uncovered(html), [], `${page} has text outside i18n`);
  }
});

test('the glossary terms hold in Catalan and Spanish (docs/07)', () => {
  const k = keysByLang();
  // antinode = antinode / antinodo, not ventre / vientre.
  const FORBIDDEN = {
    ca: [/\bventres?\b/i, /\bprecisió real\b/i, /emmarcau/, /recomenar/],
    es: [/\bvientres?\b/i, /\bprecisión real\b/i],
  };
  for (const [lang, patterns] of Object.entries(FORBIDDEN)) {
    for (const [key, value] of k[lang]) {
      for (const p of patterns) assert.ok(!p.test(value), `${lang} ${key} uses ${p}: "${value}"`);
    }
  }
});

test('the scanner finds what it is meant to find', () => {
  // Proves the page test above is not vacuous: each shape it must catch, caught.
  assert.deepStrictEqual(uncovered('<p>Bonjour tout le monde</p>'), ['text "Bonjour tout le monde"']);
  assert.deepStrictEqual(uncovered('<p data-i18n="a.b">Bonjour</p>'), []);
  assert.deepStrictEqual(uncovered('<div data-i18n-html="a.b"><strong>Deux</strong> mots</div>'), []);
  assert.deepStrictEqual(uncovered('<nav aria-label="Navigation principale"></nav>'), ['@aria-label "Navigation principale" on <nav>']);
  assert.deepStrictEqual(uncovered('<nav aria-label="Nav" data-i18n-aria="nav.aria"></nav>'), []);
  assert.deepStrictEqual(uncovered('<script>const x = "Bonjour tout";</script>'), []);
  assert.deepStrictEqual(uncovered('<title>Accueil</title>'), ['<title> has no data-i18n', 'text "Accueil"']);
  assert.deepStrictEqual(uncovered('<!DOCTYPE html><html lang="fr"></html>'), []);
});
