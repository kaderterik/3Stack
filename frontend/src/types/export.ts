export const exportNames = {
  original: 'original_model.glb',
  edited: 'edited_model.glb',
  parameters: 'simulation_parameters.json',
  png: 'comparison_sheet.png',
  pdf: 'comparison_sheet.pdf',
  zip: 'rhinoplasty_simulation_export.zip',
} as const

export type ExportKind = keyof typeof exportNames
