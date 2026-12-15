/* Close the open <details> elements of a page on page load and on instant
   navigation. This prevents stale open state from leaking across pages when
   Material's instant navigation is enabled.

   The Notes and References sections of the API reference stay open:
   mkdocstrings renders them as <details open> in a ".doc" element, and
   they hold the model equations and the citations. */
function closeAllDetails() {
  document.querySelectorAll(".md-content details[open]").forEach(function (el) {
    if (!el.closest(".doc")) {
      el.removeAttribute("open");
    }
  });
}

// Initial page load
document.addEventListener("DOMContentLoaded", closeAllDetails);

// Material instant navigation (fires on every page swap)
if (typeof document$ !== "undefined") {
  document$.subscribe(closeAllDetails);
}
