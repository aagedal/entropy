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
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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
    /// Optional per-run spending cap in USD (overrides `[budget] session_usd` for this run
    /// unless `--max-cost` is passed explicitly).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_cost_usd: Option<f64>,
    /// Whether this automation is active (defaults to `true`).
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_true() -> bool {
    true
}

impl AutomationConfig {
    /// Validates the automation's name, prompt, schedule syntax (including calendar reachability),
    /// and optional `sandbox` / `approvals` / `max_steps` overrides.
    pub fn validate(&self) -> Result<ScheduleSpec, String> {
        if self.name.trim().is_empty() {
            return Err("automation `name` cannot be empty".into());
        }
        if self.prompt.trim().is_empty() {
            return Err(format!("automation `{}` has an empty `prompt`", self.name));
        }
        if let Some(sb) = self
            .sandbox
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && !matches!(
                sb.to_ascii_lowercase().as_str(),
                "off" | "workspace" | "workspace-net"
            )
        {
            return Err(format!(
                "automation `{}` has invalid `sandbox` value `{sb}` (expected `off`, `workspace`, or `workspace-net`)",
                self.name
            ));
        }
        if let Some(app) = self
            .approvals
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            && !matches!(
                app.to_ascii_lowercase().as_str(),
                "commands" | "everything" | "never"
            )
        {
            return Err(format!(
                "automation `{}` has invalid `approvals` value `{app}` (expected `commands`, `everything`, or `never`)",
                self.name
            ));
        }
        if self.max_steps == Some(0) {
            return Err(format!(
                "automation `{}` `max_steps` must be >= 1",
                self.name
            ));
        }
        if let Some(usd) = self.max_cost_usd
            && !(usd.is_finite() && usd >= 0.0)
        {
            return Err(format!(
                "automation `{}` `max_cost_usd` must be a non-negative USD amount",
                self.name
            ));
        }
        let spec = ScheduleSpec::parse(&self.schedule).map_err(|e| {
            format!(
                "automation `{}` invalid schedule `{}`: {e}",
                self.name, self.schedule
            )
        })?;
        if spec.next_run_after(0).is_none() {
            return Err(format!(
                "automation `{}` schedule `{}` never matches any valid calendar date",
                self.name, self.schedule
            ));
        }
        Ok(spec)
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
    dom_wildcard: bool,
    dow_wildcard: bool,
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
        // Vixie/cronie treat any DOM/DOW field starting with `*` (including `*/2`) as
        // unrestricted for the OR rule below, so `0 0 */2 * 1` means odd days that are Mondays.
        let dom_wildcard = fields[2].trim().starts_with('*');
        let dow_wildcard = fields[4].trim().starts_with('*');
        Ok(Self {
            minutes,
            hours,
            doms,
            months,
            dows,
            dom_wildcard,
            dow_wildcard,
        })
    }

    pub fn matches_utc(&self, minute: u8, hour: u8, dom: u8, month: u8, dow: u8) -> bool {
        if minute > 59 || hour > 23 || dom == 0 || dom > 31 || month == 0 || month > 12 {
            return false;
        }
        let day_ok = if !self.dom_wildcard && !self.dow_wildcard {
            // Standard Vixie/POSIX cron: when both DOM and DOW are explicitly restricted,
            // match if EITHER condition holds.
            ((self.doms >> dom) & 1) != 0 || ((self.dows >> (dow % 7)) & 1) != 0
        } else {
            ((self.doms >> dom) & 1) != 0 && ((self.dows >> (dow % 7)) & 1) != 0
        };
        ((self.minutes >> minute) & 1) != 0
            && ((self.hours >> hour) & 1) != 0
            && ((self.months >> month) & 1) != 0
            && day_ok
    }

    /// Finds the next UTC matching epoch second strictly after `now_epoch_secs`, jumping across
    /// non-matching days/hours so leap-day schedules (e.g. `0 0 29 2 *`) resolve fast across up
    /// to 8 years.
    pub fn next_run_after(&self, now_epoch_secs: u64) -> Option<u64> {
        let mut secs = ((now_epoch_secs / 60).saturating_add(1)).saturating_mul(60);
        // 8 years covers every leap-year gap (including century non-leap years like 2100).
        let max_secs = secs.saturating_add(8 * 366 * 86_400);
        while secs < max_secs {
            let (month, dom, hour, minute, dow) = utc_calendar_fields(secs);
            let month_ok = ((self.months >> month) & 1) != 0;
            let day_ok = if !self.dom_wildcard && !self.dow_wildcard {
                ((self.doms >> dom) & 1) != 0 || ((self.dows >> (dow % 7)) & 1) != 0
            } else {
                ((self.doms >> dom) & 1) != 0 && ((self.dows >> (dow % 7)) & 1) != 0
            };
            if !month_ok || !day_ok {
                // Jump to 00:00 UTC of the next day.
                secs = ((secs / 86_400).saturating_add(1)).saturating_mul(86_400);
                continue;
            }
            if ((self.hours >> hour) & 1) == 0 {
                // Jump to the top of the next hour.
                secs = ((secs / 3_600).saturating_add(1)).saturating_mul(3_600);
                continue;
            }
            if ((self.minutes >> minute) & 1) != 0 {
                return Some(secs);
            }
            secs = secs.saturating_add(60);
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
        let (range_str, step, has_step) = match part.split_once('/') {
            Some((r, s)) => {
                let step: u8 = s
                    .trim()
                    .parse()
                    .map_err(|_| format!("invalid step `{s}` in `{field}`"))?;
                if step == 0 {
                    return Err(format!("step cannot be 0 in `{field}`"));
                }
                (r.trim(), step, true)
            }
            None => (part, 1u8, false),
        };
        let upper_bound = if wrap_seven_to_zero { 6 } else { max };
        let (start, end) = if range_str == "*" {
            (min, upper_bound)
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
            // Standard cron: `N/step` expands `N, N+step, ... <= upper_bound`.
            if has_step {
                let norm = if wrap_seven_to_zero && val == 7 { 0 } else { val };
                (norm, upper_bound)
            } else {
                (val, val)
            }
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

        // `N/step` expands `N, N+step, ...` up to the field maximum.
        let stepped = CronSchedule::parse("5/15 * * * *").unwrap();
        assert!(stepped.matches_utc(5, 0, 1, 1, 0));
        assert!(stepped.matches_utc(20, 0, 1, 1, 0));
        assert!(stepped.matches_utc(35, 0, 1, 1, 0));
        assert!(stepped.matches_utc(50, 0, 1, 1, 0));
        assert!(!stepped.matches_utc(10, 0, 1, 1, 0));

        // Leap-day schedules find the next Feb 29 (2028-02-29 after 2026-12-29).
        let leap = ScheduleSpec::parse("0 0 29 2 *").unwrap();
        let leap_next = leap.next_run_after(base_ts).unwrap();
        let (lm, ld, lh, lmin, _) = utc_calendar_fields(leap_next);
        assert_eq!((lm, ld, lh, lmin), (2, 29, 0, 0));

        // DOM + DOW both restricted follow POSIX OR semantics.
        let dom_or_dow = CronSchedule::parse("0 0 15 * 1").unwrap();
        assert!(dom_or_dow.matches_utc(0, 0, 15, 3, 4)); // DOM matches
        assert!(dom_or_dow.matches_utc(0, 0, 3, 3, 1)); // DOW matches
        assert!(!dom_or_dow.matches_utc(0, 0, 3, 3, 4)); // neither matches
        // A stepped `*/N` DOM still counts as a wildcard, so DOM and DOW are ANDed.
        let stepped_dom = CronSchedule::parse("0 0 */2 * 1").unwrap();
        assert!(stepped_dom.matches_utc(0, 0, 3, 3, 1)); // odd day and Monday
        assert!(!stepped_dom.matches_utc(0, 0, 3, 3, 4)); // odd day, not Monday
        assert!(!stepped_dom.matches_utc(0, 0, 2, 3, 1)); // Monday, even day

        // Out-of-range fields return false instead of overflowing shift bit-widths.
        let any_cron = CronSchedule::parse("* * * * *").unwrap();
        assert!(!any_cron.matches_utc(64, 0, 1, 1, 0));
        assert!(!any_cron.matches_utc(0, 32, 1, 1, 0));
        assert!(!any_cron.matches_utc(0, 0, 0, 1, 0));
        assert!(!any_cron.matches_utc(0, 0, 32, 1, 0));
        assert!(!any_cron.matches_utc(0, 0, 1, 0, 0));
        assert!(!any_cron.matches_utc(0, 0, 1, 17, 0));

        // Impossible calendar dates and invalid sandbox/approvals/max_steps fail validation.
        let bad_date = AutomationConfig {
            name: "feb31".into(),
            schedule: "0 0 31 2 *".into(),
            prompt: "hi".into(),
            profile: None,
            sandbox: None,
            approvals: None,
            max_steps: None,
            max_cost_usd: None,
            enabled: true,
        };
        assert!(bad_date.validate().is_err());

        let bad_sb = AutomationConfig {
            schedule: "every 10m".into(),
            sandbox: Some("workspce".into()),
            ..bad_date.clone()
        };
        assert!(bad_sb.validate().is_err());

        let bad_app = AutomationConfig {
            schedule: "every 10m".into(),
            approvals: Some("bogus".into()),
            ..bad_date.clone()
        };
        assert!(bad_app.validate().is_err());

        let negative_cost = AutomationConfig {
            schedule: "every 10m".into(),
            max_cost_usd: Some(-1.0),
            ..bad_date.clone()
        };
        assert!(negative_cost.validate().is_err());

        let zero_steps = AutomationConfig {
            schedule: "every 10m".into(),
            max_steps: Some(0),
            ..bad_date
        };
        assert!(zero_steps.validate().is_err());
    }
}
