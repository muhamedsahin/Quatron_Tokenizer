//! Gerçek süreç bellek (RSS / Peak RSS) ölçümü (sıfır dış bağımlılık).

/// Bayt cinsinden anlık ve tepe yerleşik bellek (RSS).
#[derive(Clone, Copy, Debug, Default)]
pub struct RssBytes {
    pub current: u64,
    pub peak: u64,
}

impl RssBytes {
    pub fn current_mb(self) -> f64 {
        self.current as f64 / (1024.0 * 1024.0)
    }

    pub fn peak_mb(self) -> f64 {
        self.peak as f64 / (1024.0 * 1024.0)
    }
}

#[cfg(windows)]
pub fn read_rss() -> RssBytes {
    use std::ffi::c_void;
    use std::mem::size_of;

    #[repr(C)]
    #[allow(non_snake_case)]
    struct ProcessMemoryCounters {
        cb: u32,
        PageFaultCount: u32,
        PeakWorkingSetSize: usize,
        WorkingSetSize: usize,
        QuotaPeakPagedPoolUsage: usize,
        QuotaPagedPoolUsage: usize,
        QuotaPeakNonPagedPoolUsage: usize,
        QuotaNonPagedPoolUsage: usize,
        PagefileUsage: usize,
        PeakPagefileUsage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
    }

    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut pmc = ProcessMemoryCounters {
        cb: size_of::<ProcessMemoryCounters>() as u32,
        PageFaultCount: 0,
        PeakWorkingSetSize: 0,
        WorkingSetSize: 0,
        QuotaPeakPagedPoolUsage: 0,
        QuotaPagedPoolUsage: 0,
        QuotaPeakNonPagedPoolUsage: 0,
        QuotaNonPagedPoolUsage: 0,
        PagefileUsage: 0,
        PeakPagefileUsage: 0,
    };
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
    if ok != 0 {
        RssBytes {
            current: pmc.WorkingSetSize as u64,
            peak: pmc.PeakWorkingSetSize as u64,
        }
    } else {
        RssBytes::default()
    }
}

#[cfg(target_os = "linux")]
pub fn read_rss() -> RssBytes {
    let Ok(s) = std::fs::read_to_string("/proc/self/status") else {
        return RssBytes::default();
    };
    let mut cur = 0u64;
    let mut peak = 0u64;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                cur = kb * 1024;
            }
        } else if let Some(rest) = line.strip_prefix("VmHWM:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|v| v.parse::<u64>().ok()) {
                peak = kb * 1024;
            }
        }
    }
    RssBytes { current: cur, peak }
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn read_rss() -> RssBytes {
    RssBytes::default()
}
