# Tool Coverage Report

Total examples analyzed: 106

## Tools Never Called

- `telecomshow_interface_detail`
- `tmf628retrieveTrackingRecord`
- `tmf642acknowledge_alarm`

## Global Tool Call Counts


| Tool                                 | Calls |
| ------------------------------------ | ----- |
| `tmf642listAlarm`                    | 62    |
| `camaraverify_location`              | 41    |
| `tmf621createTroubleTicket`          | 32    |
| `tmf621listTroubleTicket`            | 18    |
| `camararetrieve_location`            | 14    |
| `nwdafget_nwdaf_analytics`           | 12    |
| `tmf642retrieveAlarm`                | 12    |
| `telecomlist_devices`                | 7     |
| `telecomshow_interfaces`             | 4     |
| `telecomshow_bgp_summary`            | 4     |
| `tmf628listMeasurementCollectionJob` | 4     |


## Per-Scenario Breakdown

### multiturn_alarm_ticket_followup (tier: multi_turn)

- Examples generated: 10
- Intended tools: `tmf621createTroubleTicket`, `tmf642listAlarm`, `tmf642retrieveAlarm`
- Tools actually called: `tmf642listAlarm` (11), `tmf642retrieveAlarm` (10), `tmf621createTroubleTicket` (10)

### parallel_alarms_and_tickets (tier: parallel)

- Examples generated: 18
- Intended tools: `tmf621listTroubleTicket`, `tmf642listAlarm`
- Tools actually called: `tmf642listAlarm` (18), `tmf621listTroubleTicket` (18)

### parallel_location_and_analytics (tier: parallel)

- Examples generated: 3
- Intended tools: `camaraverify_location`, `nwdafget_nwdaf_analytics`
- Tools actually called: `nwdafget_nwdaf_analytics` (3), `camaraverify_location` (3)

### parallel_perf_jobs_and_alarms (tier: parallel)

- Examples generated: 4
- Intended tools: `tmf628listMeasurementCollectionJob`, `tmf642listAlarm`
- Tools actually called: `tmf628listMeasurementCollectionJob` (4), `tmf642listAlarm` (4)

### sequential_alarm_to_analytics (tier: sequential)

- Examples generated: 3
- Intended tools: `nwdafget_nwdaf_analytics`, `tmf642listAlarm`
- Tools actually called: `tmf642listAlarm` (3), `nwdafget_nwdaf_analytics` (6)

### sequential_alarm_to_ticket (tier: sequential)

- Examples generated: 2
- Intended tools: `tmf621createTroubleTicket`, `tmf642listAlarm`, `tmf642retrieveAlarm`
- Tools actually called: `tmf642listAlarm` (2), `tmf642retrieveAlarm` (2), `tmf621createTroubleTicket` (2)

### single_check_alarms (tier: single_tool)

- Examples generated: 19
- Intended tools: `tmf642listAlarm`
- Tools actually called: `tmf642listAlarm` (22)

### single_create_trouble_ticket (tier: single_tool)

- Examples generated: 20
- Intended tools: `tmf621createTroubleTicket`
- Tools actually called: `tmf621createTroubleTicket` (20)

### single_get_nwdaf_analytics (tier: single_tool)

- Examples generated: 2
- Intended tools: `nwdafget_nwdaf_analytics`
- Tools actually called: `nwdafget_nwdaf_analytics` (3), `tmf642listAlarm` (2), `telecomlist_devices` (1)

### single_show_bgp_summary (tier: single_tool)

- Examples generated: 2
- Intended tools: `telecomshow_bgp_summary`
- Tools actually called: `telecomshow_bgp_summary` (4), `telecomlist_devices` (2)

### single_show_interfaces (tier: single_tool)

- Examples generated: 4
- Intended tools: `telecomshow_interfaces`
- Tools actually called: `telecomshow_interfaces` (4), `telecomlist_devices` (4)

### single_verify_device_location (tier: single_tool)

- Examples generated: 19
- Intended tools: `camaraverify_location`
- Tools actually called: `camaraverify_location` (38), `camararetrieve_location` (14)

