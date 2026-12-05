/**
 * banner.js
 * Wittenberg — Le bandeau « checkpoint synthétique », sur toutes les pages.
 *
 * `/api/health` porte `do_not_report` : null quand les chiffres du run sont citables,
 * une phrase quand ils ne le sont pas (docs/05 §3). `src/train.py` écrit ce champ dans
 * les métriques de tout run construit sur des sessions SYNTH-*, où la précision mesure
 * à quel point le réseau a inversé la formule qui a dessiné les images — et rien du
 * tout au sujet d'une plaque.
 *
 * L'application sert volontiers un tel checkpoint ; ce qu'elle ne doit pas faire, c'est
 * laisser le nombre à l'écran ressembler à un résultat. D'où ce bandeau, sur toutes les
 * pages et non sur le seul analyseur : les tableaux de données et les pages de méthode
 * décrivent le même modèle.
 *
 * Il est accroché au champ, jamais à une constante : le jour où un vrai checkpoint
 * remplacera celui-ci, `do_not_report` deviendra null et le bandeau disparaîtra de
 * lui-même. Personne n'aura à penser à l'enlever.
 *
 * **Il pousse la page, il ne la couvre pas.** Il a longtemps été le premier enfant de
 * `body`, avec un z-index supérieur à celui de la barre de navigation : au sommet de la
 * page il se peignait par-dessus les cinq liens du menu et en mangeait les clics. Il est
 * désormais fixe SOUS la nav et publie sa hauteur mesurée dans `--banner-h`, que la
 * feuille de style ajoute partout où quelque chose se cale sous la barre fixe.
 *
 * **Il se ferme, pour la session et pas davantage.** Un avertissement qu'on ne peut pas
 * écarter finit par être lu comme un décor. Le bouton le range pour la durée de l'onglet
 * — `sessionStorage`, pas `localStorage` — et la clé rangée est la phrase du serveur
 * elle-même : un autre run, une autre phrase, et le bandeau revient sans que personne ait
 * à vider quoi que ce soit. Rouvrir l'application le fait revenir aussi. §4 exige qu'un
 * chiffre synthétique ne passe jamais pour un résultat ; elle n'exige pas que la même
 * phrase reste en travers de l'écran à chacune des cinq pages.
 */
(function (root, factory) {
  var adapter = (typeof module !== 'undefined' && module.exports)
    ? require('./adapter.js')
    : root.WittenbergAdapter;
  var api = factory(root, adapter);
  root.WittenbergBanner = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function (root, adapter) {
  'use strict';

  // ── Les règles, sans DOM ──────────────────────────────────────────────────

  var STORAGE_KEY = 'wittenberg_banner_dismissed';

  var FALLBACK_LABEL =
    'Modèle entraîné sur des images synthétiques : aucun chiffre affiché ici ne décrit '
    + 'une plaque réelle.';

  /**
   * `sessionStorage` jette dans les modes privés de certains navigateurs, et une lecture
   * qui jette ne doit pas empêcher le bandeau de paraître. Un stockage indisponible est
   * traité comme un stockage vide : le bandeau s'affiche, et le bouton le referme pour
   * la page en cours.
   */
  function safeStorage(storage) {
    return {
      get: function () {
        try { return storage ? storage.getItem(STORAGE_KEY) : null; } catch (e) { return null; }
      },
      set: function (value) {
        try { if (storage) storage.setItem(STORAGE_KEY, value); } catch (e) { /* sans effet */ }
      }
    };
  }

  /**
   * Le bandeau paraît quand le run porte une phrase et que cette phrase-là n'a pas été
   * écartée. Comparer le texte, et non un booléen, est ce qui le fait revenir quand le
   * checkpoint change : la marque laissée par un run ne vaut pas pour le suivant.
   */
  function shouldRender(doNotReport, dismissed) {
    if (!doNotReport) return false;
    return dismissed !== doNotReport;
  }

  /** Ce que la feuille de style lira dans `--banner-h`. */
  function bannerHeight(pixels) {
    return (pixels > 0 ? Math.ceil(pixels) : 0) + 'px';
  }

  // ── La moitié qui obéit ───────────────────────────────────────────────────

  function mount(doc, storage, translate) {
    var store = safeStorage(storage);
    var bar = null;
    var observer = null;
    var onResize = null;

    function setHeight(pixels) {
      doc.documentElement.style.setProperty('--banner-h', bannerHeight(pixels));
    }

    function measure() {
      if (bar) setHeight(bar.offsetHeight);
    }

    function remove() {
      if (!bar) return;
      if (observer) { observer.disconnect(); observer = null; }
      if (onResize) { root.removeEventListener('resize', onResize); onResize = null; }
      if (bar.parentNode) bar.parentNode.removeChild(bar);
      bar = null;
      // La page reprend sa place aussitôt : le bandeau fermé ne laisse pas de trou.
      setHeight(0);
    }

    function render(text) {
      bar = doc.createElement('div');
      bar.id = 'synthetic-banner';
      bar.setAttribute('role', 'status');

      var textBox = doc.createElement('div');
      textBox.className = 'banner-text';

      // `data-i18n` plutôt qu'un texte figé : le sélecteur de langue réapplique les
      // traductions à tout le document, donc le bandeau suit le changement de langue
      // sans que ce fichier ait à écouter quoi que ce soit.
      var strong = doc.createElement('strong');
      strong.setAttribute('data-i18n', 'analyser.synthetic_banner');
      strong.textContent = translate('analyser.synthetic_banner', FALLBACK_LABEL);
      textBox.appendChild(strong);

      // La phrase du serveur est ajoutée telle quelle : elle dit précisément ce que la
      // précision de ce run mesure, et c'est le run lui-même qui la porte.
      var detail = doc.createElement('div');
      detail.className = 'banner-detail';
      detail.textContent = text;
      textBox.appendChild(detail);

      bar.appendChild(textBox);

      var close = doc.createElement('button');
      close.type = 'button';
      close.className = 'banner-close';
      close.setAttribute('data-i18n-aria', 'analyser.synthetic_banner_close');
      close.setAttribute('aria-label', translate('analyser.synthetic_banner_close', 'Fermer'));
      close.textContent = '×';
      close.addEventListener('click', function () {
        store.set(text);
        remove();
      });
      bar.appendChild(close);

      // Sous la nav dans le DOM comme à l'écran : la tabulation atteint les cinq liens du
      // menu avant l'avertissement, c'est-à-dire dans l'ordre où on les voit.
      var nav = doc.querySelector('nav.nav');
      if (nav && nav.parentNode === doc.body && nav.nextSibling) {
        doc.body.insertBefore(bar, nav.nextSibling);
      } else {
        doc.body.appendChild(bar);
      }

      measure();

      // Le texte se replie autrement selon la largeur et selon la langue ; la hauteur
      // publiée doit suivre, sinon la page se décale d'un cran au premier redimensionnement.
      if (typeof root.ResizeObserver === 'function') {
        observer = new root.ResizeObserver(measure);
        observer.observe(bar);
      } else if (root.addEventListener) {
        onResize = measure;
        root.addEventListener('resize', onResize);
      }
    }

    return {
      show: function (doNotReport) {
        if (!shouldRender(doNotReport, store.get())) return false;
        render(doNotReport);
        return true;
      },
      hide: remove
    };
  }

  function check(doc, storage) {
    var config = root.WITTENBERG_CONFIG;
    var url = (config ? config.url('/api/health') : '/api/health');

    function translate(key, fallback) {
      return (root.WI18n && root.WI18n.t) ? root.WI18n.t(key) : fallback;
    }

    return root.fetch(url, { headers: { 'Accept': 'application/json' } })
      .then(function (response) { return response.ok ? response.json() : null; })
      .then(function (health) {
        var info = adapter.mapHealth(health);
        if (info.doNotReport) mount(doc, storage, translate).show(info.doNotReport);
      })
      .catch(function () {
        // Backend injoignable : pas de bandeau. Une absence de bandeau sur une API
        // morte n'est pas un mensonge — aucun chiffre n'est affiché non plus — alors
        // qu'une boîte d'erreur sur chacune des cinq pages le serait.
      });
  }

  if (typeof document !== 'undefined') {
    var start = function () { check(document, root.sessionStorage); };
    if (document.readyState === 'loading') {
      document.addEventListener('DOMContentLoaded', start);
    } else {
      start();
    }
  }

  return {
    STORAGE_KEY: STORAGE_KEY,
    shouldRender: shouldRender,
    bannerHeight: bannerHeight,
    mount: mount,
    check: check
  };
});
