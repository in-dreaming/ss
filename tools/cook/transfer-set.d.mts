export interface TransferSetFile {
  relative: string;
  bytes: number;
  sha256: string;
}

export interface TransferSet {
  algorithm: string;
  sha256: string | null;
  fileCount: number;
  totalBytes: number;
  missing: string[];
  files: TransferSetFile[];
}

export interface TransferSetEntry {
  relative: string;
  file: string;
}

export declare const TRANSFER_SET_ALGORITHM: string;
export declare function transferSetFiles(relativeGltf: string): Promise<TransferSetEntry[]>;
export declare function computeTransferSet(relativeGltf: string): Promise<TransferSet>;
