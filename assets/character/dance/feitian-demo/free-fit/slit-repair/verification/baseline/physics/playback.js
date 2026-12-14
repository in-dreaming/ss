import {loadClothCache as loadCache} from '../../physics/playback.js';
export async function loadClothCache(base=new URL('./',import.meta.url)) {
  const c=await loadCache(base);
  if(c.fixture||c.model!=='tiny_nedo_v3_w32'||!c.v3Active||!c.regions.includes('skirt')||!c.regions.includes('ribbon')) throw Error('Wrong Feitian skirt/ribbon cache');
  return c;
}
