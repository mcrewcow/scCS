// Individual disclosures also work without JavaScript.
document.addEventListener("DOMContentLoaded", () => {
  const steps = Array.from(document.querySelectorAll("details.sccs-prep"));
  if (steps.length < 2) return;
  const control = document.createElement("button");
  control.type = "button";
  control.className = "sccs-all-steps";
  const custom = steps.some(step => step.hasAttribute("data-custom-label"));
  function update() {
    const allOpen = steps.every((step) => step.open);
    control.textContent = (allOpen ? "Collapse " : "Expand ") +
      (custom ? "code blocks" : "all setup and export code");
    control.setAttribute("aria-expanded", String(allOpen));
  }
  control.addEventListener("click", () => {
    const open = steps.some((step) => !step.open);
    steps.forEach((step) => { step.open = open; });
    update();
  });
  steps.forEach((step) => step.addEventListener("toggle", update));
  update();
  steps[0].before(control);
});
