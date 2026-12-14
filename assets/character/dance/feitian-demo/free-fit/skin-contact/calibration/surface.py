"""Aera's posed lower-limb surface, in source-skin index order or compact collision-mesh order."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np

@dataclass(frozen=True)
class LowerLimbSurface:
    vertex_ids: np.ndarray
    face_ids: np.ndarray
    indices: np.ndarray
    regions: np.ndarray
    names: tuple
    source_vertex_count: int

    @classmethod
    def load(cls,path=Path(__file__).with_name('topology.json')):
        t=json.loads(Path(path).read_text(encoding='utf8'))
        if t['schema']!='ss-aera-lower-limb-skin/1': raise ValueError('Unknown Aera collision surface format')
        return cls(np.array(t['sourceVertexIds'],np.int32),np.array(t['sourceFaceIds'],np.int32),np.array(t['indices'],np.int32).reshape(-1,3),np.array(t['regions'],np.uint8),tuple(t['regionNames']),int(t['bodyVertexCount']))

    def filter_faces(self, *,side=None,parts=None):
        """Return a mask in collider face order. Example parts = ('knee','ankle')."""
        if side not in (None,'left','right'): raise ValueError('side must be left, right or None')
        if isinstance(parts,str):parts=[parts]
        parts=None if parts is None else set(x.lower() for x in parts)
        if parts is not None and not parts<={'knee','shank','ankle','foot','toe'}:raise ValueError('Unknown lower-limb region')
        keep=[not (side and not name.startswith(side)) and (parts is None or name.removeprefix('left').removeprefix('right').lower() in parts) for name in self.names]
        return np.array(keep,dtype=bool)[self.regions]

    def sample(self,body_world):
        """Sample the visible Aera body in its existing world-space pose. Appended face/head vertices are allowed."""
        x=np.asarray(body_world)
        if x.ndim!=2 or x.shape[1]!=3 or len(x)<self.source_vertex_count:raise ValueError('Expected all source Body skin vertices in world space')
        return np.ascontiguousarray(x[self.vertex_ids])

    def sample_triangles(self,body_world,*,side=None,parts=None):
        return self.sample(body_world)[self.indices[self.filter_faces(side=side,parts=parts)]]