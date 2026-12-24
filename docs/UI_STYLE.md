# UI style guide

This guide records the styles currently defined in `frontend/src/index.css`. It describes presentation only; it does not certify clinical usability, accessibility conformance, or regulatory status.

## Surfaces and tokens

- App and viewer surfaces use the existing dark neutral tokens: app `#16181b`, panel `#1e2125`, surface `#24282e`, hover `#2a2f36`, and active `#313740`.
- The single interaction accent is `#3b82c4`. Existing warning and failure colors are amber `#eab308` and red `#ef4444`. Green is reserved for technical state only and must not communicate that a patient or finding is safe.
- Borders are 1px. Radii are 2px, 3px, or 4px. The type stack uses Inter when installed, then system fonts. Measurement values use tabular numerals; identifiers use a monospace stack.
- Spacing should follow a 4px base grid. Prefer dense tables and flat panels. Do not use gradients, blur, glow, decorative hero sections, or unverified performance graphics.

## Data and state presentation

- The persistent application banner says `RESEARCH USE ONLY`. Demo records and schematic viewports carry a persistent `SYNTHETIC DEMO DATA` label.
- Missing image series, measurements, model outputs, and evaluation results render as `Not available`; they must not be replaced by zero, a default score, or a simulated result.
- Loading, empty, offline, and error states are distinct. A successful API response alone does not establish clinical validation.
- The CT canvas is a schematic placeholder until a real DICOM volume is loaded and rendered. It must not be presented as diagnostic imagery.
- Do not use patient identifiers or dates in example overlays. Use `Not available` unless the value comes from a de-identified source record.

## Limits

The current global stylesheet uses a dark theme for the worklist and report areas as well as the viewer. A separate light neutral worklist/report theme remains an implementation gap. WCAG contrast and keyboard behavior have not been independently measured, so no conformance claim is made.
