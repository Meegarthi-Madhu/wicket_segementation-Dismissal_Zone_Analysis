export interface Point {
  frame: number;
  time: number;
  x: number;
  y: number;
  confidence: number;
  origin?: string;
}

export interface Bounce {
  candidate_frame: number;
  timestamp: number;
  x: number;
  y: number;
  score?: number;
  rank?: number;
  physical_contact_verified?: boolean;
  rejection_reasons?: string[];
}

export interface Delivery {
  event_id: string;
  localization: {
    start_seconds: number;
    end_seconds: number;
  };
  legacy?: {
    fresh_observations?: number;
    status?: string;
  };
  advanced?: {
    status?: string;
    observations?: number;
    trajectory?: Point[];
    provisional_bounces?: Bounce[];
    rejected_bounces?: Bounce[];
    physical_contact_verified?: boolean;
    top_provisional_bounce_frame?: number | null;
    coordinate_system?: string;
    source_start_frame?: number;
    source_end_frame_exclusive?: number;
  };
}

export interface Analysis {
  schema_version?: string;
  analysis_status?: string;
  source: {
    video?: string;
    sha256?: string;
    fps: number;
    width: number;
    height: number;
  };
  advanced_engine?: { device?: string | null };
  scoreboard?: {
    wicket_candidates?: number;
    format?: string;
    processed_samples?: number;
  };
  summary: {
    localized_deliveries?: number;
    legacy_observations?: number;
    advanced_observations?: number;
    advanced_trajectories?: number;
    advanced_provisional_bounces?: number;
    processing_seconds?: number;
    context_clips?: number;
  };
  validation?: {
    advanced_geometry_available?: boolean;
    physical_bounce_accuracy_verified?: boolean;
    independent_accuracy_verified?: boolean;
    production_approved?: boolean;
  };
  events: Delivery[];
}

export interface Capabilities {
  live_analysis_enabled: boolean;
  maximum_upload_bytes: number;
  maximum_parallel_jobs: number;
  upload_format: string;
  progress_type: string;
  processing_device?: string;
  public_max_duration_seconds?: number;
}

export interface Job {
  job_id: string;
  status: string;
  results_available?: boolean;
  current_stage?: string | null;
  processing_device?: string | null;
  error?: string;
}
