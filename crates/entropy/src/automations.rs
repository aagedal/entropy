//! Declarative scheduled automations (`[[automations]]` in `config.toml`).
//!
//! Inspired by OpenCode `/automation` and Hermes `v1.1.2` routine scheduling, with zero extra
//! crate dependencies: supports standard 5-field UTC cron expressions (`"0 8 * * 1-5"`) and
//! human-readable interval shorthands (`"every 30m"`, `"every 2h"`, `"daily 09:00"`).
//!
//! Project-level `[[automations]]` entries are strictly trust-gated so untrusted repositories
//! can never schedule unattended prompts or commands.

use serde::{Deserialize, Serialize};

/// One declarative automation routine configured under `[[automations]]` in `config.toml`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutomationConfig {
    /// Short unique identifier (e.g. `"nightly-tests"`, `"pr-audit"`).
    pub name: String,
    /// Schedule specification: 5-field UTC cron (`"0 8 * * 1-5"`), interval (`"every 30m"`,
    /// `"every 2h"`), or daily time (`"daily 08:30"`).
    pub schedule: String,
    /// Prompt executed when the automation runs.
    pub prompt: String,
    /// Optional named profile from `[profiles.<name>]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    /// Optional sandbox override (`"off"`, `"workspace"`, `"workspace-net"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sandbox: Option<String>,
    /// Optional approval policy override (`"commands"`, `"everything"`, `"never"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub approvals: Option<String>,
    /// Optional step cap override (defaults to `40` for unattended runs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<usize>,
    /// Whether this automation is active (defaults to `true`).
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

impl AutomationConfig {
    /// Validates the automation's name, prompt, and schedule syntax.
    pub fn validate(&self) -> Result<ScheduleSpec, String> {
        if self.name.trim().is_empty() {
            return Err("automation `name` cannot be empty".into());
        }
        if self.prompt.trim().is_empty() {
            return Err(format!("automation `{}` has an empty `prompt`", self.name));
        }
        ScheduleSpec::parse(&self.schedule)
            .map_err(|e| format!("automation `{}` invalid schedule `{}`: {e}", self.name, self.schedule))
    }
}

/// Parsed schedule specification for an automation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleSpec {
    /// Standard 5-field UTC cron expression (`minute hour day-of-month month day-of-week`).
    Cron(CronSchedule),
    /// Fixed interval in seconds (e.g. `"every 30m"` -> `1800`).
    IntervalSecs(u64),
}

impl ScheduleSpec {
    /// Parses a cron expression (`"*/15 * * * *"`), interval (`"every 30m"`, `"every 2h"`,
    /// `"every 1d"`), or daily shorthand (`"daily 08:30"`).
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("schedule is empty".into());
        }
        let lower = trimmed.to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("every ") {
            let token = rest.trim();
            if let Some(m) = token.strip_suffix('m').or_else(|| token.strip_suffix("min")) {
                let n: u64 = m
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid minutes in `{trimmed}`"))?;
                if n == 0 {
                    return Err("interval must be > 0".into());
                }
                return Ok(Self::IntervalSecs(n.saturating_mul(60)));
            }
            if let Some(h) = token.strip_suffix('h').or_else(|| token.strip_suffix("hr")) {
                let n: u64 = h
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid hours in `{trimmed}`"))?;
                if n == 0 {
                    return Err("interval must be > 0".into());
                }
                return Ok(Self::IntervalSecs(n.saturating_mul(3600)));
            }
            if let Some(d) = token.strip_suffix('d') {
                let n: u64 = d
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid days in `{trimmed}`"))?;
                if n == 0 {
                    return Err("interval must be > 0".into());
                }
                return Ok(Self::IntervalSecs(n.saturating_mul(86400)));
            }
            return Err(format!(
                "expected `every <N>m`, `every <N>h`, or `every <N>d`, got `{trimmed}`"
            ));
        }
        if let Some(rest) = lower.strip_prefix("daily ") {
            let (hh, mm) = rest
                .trim()
                .split_once(':')
                .ok_or_else(|| format!("expected `daily HH:MM`, got `{trimmed}`"))?;
            let hour: u8 = hh
                .trim()
                .parse()
                .map_err(|_| format!("invalid hour in `{trimmed}`"))?;
            let min: u8 = mm
                .trim()
                .parse()
                .map_err(|_| format!("invalid minute in `{trimmed}`"))?;
            if hour > 23 || min > 59 {
                return Err(format!("time out of range in `{trimmed}`"));
            }
            return Ok(Self::Cron(CronSchedule::parse(&format!("{min} {hour} * * *"))?));
        }
        match lower.as_str() {
            "@hourly" => return Ok(Self::Cron(CronSchedule::parse("0 * * * *")?)),
            "@daily" | "@midnight" => return Ok(Self::Cron(CronSchedule::parse("0 0 * * *")?)),
            "@weekly" => return Ok(Self::Cron(CronSchedule::parse("0 0 * * 0")?)),
            _ => {}
        }
        Ok(Self::Cron(CronSchedule::parse(trimmed)?))
    }

    /// Computes the next Unix epoch timestamp (seconds, UTC) strictly after `now_epoch_secs`.
    pub fn next_run_after(&self, now_epoch_secs: u64) -> Option<u64> {
        match self {
            Self::IntervalSecs(secs) => {
                let s = (*secs).max(60);
                Some(now_epoch_secs.saturating_add(s))
            }
            Self::Cron(cron) => cron.next_run_after(now_epoch_secs),
        }
    }
}

/// Bitmask-backed 5-field UTC cron schedule (`minute hour dom month dow`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronSchedule {
    minutes: u64, // bits 0..=59
    hours: u32,   // bits 0..=23
    doms: u32,    // bits 1..=31
    months: u16,  // bits 1..=12
    dows: u8,     // bits 0..=6 (0 = Sunday)
}

impl CronSchedule {
    pub fn parse(expr: &str) -> Result<Self, String> {
        let fields: Vec<&str> = expr.split_whitespace().collect();
        if fields.len() != 5 {
            return Err(format!(
                "expected 5 cron fields (min hour dom month dow), got {}",
                fields.len()
            ));
        }
        let minutes = parse_cron_field(fields[0], 0, 59, false)?;
        let hours = parse_cron_field(fields[1], 0, 23, false)? as u32;
        let doms = parse_cron_field(fields[2], 1, 31, false)? as u32;
        let months = parse_cron_field(fields[3], 1, 12, false)? as u16;
        let dows = parse_cron_field(fields[4], 0, 7, true)? as u8;
        Ok(Self {
            minutes,
            hours,
            doms,
            months,
            dows,
        })
    }

    pub fn matches_utc(&self, minute: u8, hour: u8, dom: u8, month: u8, dow: u8) -> bool {
        ((self.minutes >> minute) & 1) != 0
            && ((self.hours >> hour) & 1) != 0
            && ((self.doms >> dom) & 1) != 0
            && ((self.months >> month) & 1) != 0
            && ((self.dows >> (dow % 7)) & 1) != 0
    }

    /// Scans forward minute-by-minute (up to 366 days) to find the next UTC matching epoch second.
    pub fn next_run_after(&self, now_epoch_secs: u64) -> Option<u64> {
        let start_min = (now_epoch_secs / 60).saturating_add(1);
        const MAX_SCAN_MINUTES: u64 = 366 * 24 * 60;
        for offset in 0..MAX_SCAN_MINUTES {
            let total_mins = start_min.saturating_add(offset);
            let secs = total_mins.saturating_mul(60);
            let (month, dom, hour, minute, dow) = utc_calendar_fields(secs);
            if self.matches_utc(minute, hour, dom, month, dow) {
                return Some(secs);
            }
        }
        None
    }
}

fn parse_cron_field(field: &str, min: u8, max: u8, wrap_seven_to_zero: bool) -> Result<u64, String> {
    let mut mask = 0u64;
    for part in field.split(',') {
        let part = part.trim();
        if part.is_empty() {
            return Err(format!("empty segment in `{field}`"));
        }
        let (range_str, step) = match part.split_once('/') {
            Some((r, s)) => {
                let step: u8 = s
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid step `{s}` in `{field}`"))?;
                if step == 0 {
                    return Err(format!("step cannot be 0 in `{field}`"));
                }
                (r.trim(), step)
            }
            None => (part, 1u8),
        };
        let (start, end) = if range_str == "*" {
            (min, if wrap_seven_to_zero { 6 } else { max })
        } else if let Some((a, b)) = range_str.split_once('-') {
            let lo: u8 = a
                .trim()
                .parse()
                .map_err(|_| format!("invalid start `{a}` in `{field}`"))?;
            let hi: u8 = b
                .trim()
                .parse()
                .map_err(|_| format!("invalid end `{b}` in `{field}`"))?;
            if lo < min || hi > max || lo > hi {
                return Err(format!("range `{range_str}` out of bounds {min}..={max}"));
            }
            (lo, hi)
        } else {
            let val: u8 = range_str
                .parse()
                .map_err(|_| format!("invalid value `{range_str}` in `{field}`"))?;
            if val < min || val > max {
                return Err(format!("value `{val}` out of bounds {min}..={max}"));
            }
            (val, val)
        };
        let mut cur = start;
        while cur <= end {
            let bit = if wrap_seven_to_zero && cur == 7 { 0 } else { cur };
            mask |= 1u64 << bit;
            match cur.checked_add(step) {
                Some(next) => cur = next,
                None => break,
            }
        }
    }
    if mask == 0 {
        return Err(format!("field `{field}` matched no values"));
    }
    Ok(mask)
}

/// Howard Hinnant's civil-from-days algorithm: converts Unix epoch seconds to
/// `(month 1..=12, day 1..=31, hour 0..=23, minute 0..=59, dow 0=Sun..=6=Sat)` in UTC.
fn utc_calendar_fields(epoch_secs: u64) -> (u8, u8, u8, u8, u8) {
    let days = (epoch_secs / 86_400) as i64;
    let rem = epoch_secs % 86_400;
    let hour = (rem / 3_600) as u8;
    let minute = ((rem % 3_600) / 60) as u8;
    // 1970-01-01 was Thursday (4).
    let dow = ((days + 4).rem_euclid(7)) as u8;

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let dom = (doy - (153 * mp + 2) / 5 + 1) as u8;
    let month = (if mp < 10 { mp + 3 } else { mp - 9 }) as u8;
    (month, dom, hour, minute, dow)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cron_intervals_daily_and_computes_next_utc_run() {
        // 2026-12-29 19:00:00 UTC is a Tuesday (dow = 2).
        let base_ts: u64 = 1_798_570_800; // check calendar conversion directly
        let (m, d, h, min, dow) = utc_calendar_fields(base_ts);
        assert_eq!((m, d, h, min), (12, 29, 19, 0));
        assert_eq!(dow, 2);

        let cron = ScheduleSpec::parse("30 19 * * 1-5").unwrap();
        let next = cron.next_run_after(base_ts).unwrap();
        assert_eq!(next - base_ts, 30 * 60);

        let every = ScheduleSpec::parse("every 15m").unwrap();
        assert_eq!(every.next_run_after(base_ts), Some(base_ts + 900));

        let daily = ScheduleSpec::parse("daily 08:15").unwrap();
        let next_daily = daily.next_run_after(base_ts).unwrap();
        let (dm, dd, dh, dmin, _) = utc_calendar_fields(next_daily);
        assert_eq!((dm, dd, dh, dmin), (12, 30, 8, 15));

        assert!(ScheduleSpec::parse("invalid").is_err());
        assert!(ScheduleSpec::parse("every 0m").is_err());
    }
}
