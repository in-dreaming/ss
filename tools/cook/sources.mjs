/**
 * Source registry. URLs, expected byte sizes and licence pointers are kept
 * here so cooking is reproducible. archiveSha256 is measured, never guessed.
 */
export const SOURCES = [
  {
    id: 'bistro',
    filename: 'Bistro_v5_2.zip',
    url: 'https://developer.nvidia.com/bistro',
    landingPage: 'https://developer.nvidia.com/orca/amazon-lumberyard-bistro',
    expectedBytes: 894377473,
    contentBytes: 1719121581,
    licence: 'CC-BY-4.0',
    notice: 'assets/notices/bistro.txt',
    extractedTo: 'assets/extracted/bistro',
    entry: ['Bistro_v5_2/BistroInterior.fbx', 'Bistro_v5_2/BistroExterior.fbx'],
  },
  {
    id: 'sponza',
    filename: 'main_sponza.zip',
    url: 'https://cdrdv2.intel.com/v1/dl/getContent/830833',
    landingPage: 'https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html',
    expectedBytes: 3987608266,
    contentBytes: null,
    licence: 'CC-BY-4.0 (with narrower header wording in credits_license.txt)',
    notice: 'assets/notices/sponza.txt',
    extractedTo: 'assets/extracted/sponza',
    entry: [],
  },
  {
    id: 'san-miguel',
    filename: 'San_Miguel.zip',
    url: 'https://casual-effects.com/g3d/data10/research/model/San_Miguel/San_Miguel.zip',
    landingPage: 'https://casual-effects.com/g3d/data10/',
    expectedBytes: 535519642,
    contentBytes: 1910092684,
    licence: 'LicenseRef-SanMiguel-Research-Educational (packaged license.txt)',
    notice: 'assets/notices/san-miguel.txt',
    extractedTo: 'assets/extracted/san-miguel',
    entry: ['san-miguel-low-poly.obj', 'san-miguel-low-poly.mtl', 'san-miguel.obj', 'san-miguel.mtl'],
  },
];

/** Tool versions are recorded in the cook log; do not silently change them. */
export const CONVERTER_VERSIONS = {
  node: process.version,
  gltfTransform: '4.5.1',
  obj2gltf: '3.2.0',
  sharp: '0.35.5',
  meshoptimizer: '1.3.0',
  sevenZip: '26.02',
};
