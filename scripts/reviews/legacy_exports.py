"""Group the historical Figure 4 exports without changing their catalogue identities."""

LEGACY_EXPORTS_JS = r"""
function isLegacyExportFamily(figure, scope, family) {
  return figure === 4 && scope === 'assembly' && family === '20261006-legacy-59fish-exports';
}

function familyLabel(figure, scope, family, entries) {
  if (!isLegacyExportFamily(figure, scope, family)) return displayLabel(family);
  const count = entries.filter(v => v.scope === scope && v.family === family).length;
  return 'Legacy 59-fish exports (' + count + ')';
}

function renderVersionChoices(container, figure, scope, family, entries, query, makeButton) {
  if (!isLegacyExportFamily(figure, scope, family)) {
    container.replaceChildren(...entries.map(makeButton));
    return;
  }
  const previous = container.querySelector('details');
  const group = document.createElement('details');
  const summary = document.createElement('summary');
  summary.textContent = 'Legacy 59-fish exports (' + entries.length + ')';
  const choices = document.createElement('div');
  choices.className = 'buttons';
  group.append(summary, choices);
  const populate = () => {
    if (group.open && !choices.childElementCount) choices.append(...entries.map(makeButton));
  };
  group.ontoggle = populate;
  group.open = Boolean(query.trim() || previous?.open);
  container.replaceChildren(group);
  populate();
}
"""
