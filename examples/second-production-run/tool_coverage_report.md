# Tool Coverage Report

Total examples analyzed: 356

## Tools Never Called
- `devicestatusget_connected_network_type`
- `devicestatusget_reachability_status`
- `devicestatusget_roaming_status`
- `udrget_authentication_subscription`

## Global Tool Call Counts

| Tool | Calls |
|---|---|
| `tmf642listAlarm` | 173 |
| `telecomrun_command` | 169 |
| `camaraverify_location` | 124 |
| `telecomshow_interfaces` | 90 |
| `nwdafget_nwdaf_analytics` | 78 |
| `camararetrieve_location` | 55 |
| `telecomshow_interface_detail` | 38 |
| `tmf621createTroubleTicket` | 35 |
| `tmf621listTroubleTicket` | 20 |
| `tmf628listMeasurementCollectionJob` | 15 |
| `telecomparallel_operation` | 15 |
| `tmf628retrieveTrackingRecord` | 7 |
| `telecomlist_device_capabilities` | 7 |
| `tmf621patchTroubleTicket` | 6 |
| `telecomshow_bgp_summary` | 6 |
| `telecomnetconf_get_operational` | 4 |
| `get_current_date` | 4 |
| `telecomrun_vendor_operation` | 3 |
| `tmf642retrieveAlarm` | 2 |
| `tmf642acknowledge_alarm` | 1 |
| `telecomlist_devices` | 1 |
| `telecomparallel_health_check` | 1 |

## Per-Scenario Breakdown

### closed_loop_alarm_correlation_remediation (tier: closed_loop)
- Examples generated: 1
- Intended tools: `nwdafget_nwdaf_analytics`, `telecomshow_interface_detail`, `tmf621createTroubleTicket`, `tmf642acknowledge_alarm`, `tmf642listAlarm`
- Tools actually called: `telecomshow_interface_detail` (1), `nwdafget_nwdaf_analytics` (1), `tmf642listAlarm` (1), `tmf642acknowledge_alarm` (1), `tmf621createTroubleTicket` (1)

### closed_loop_performance_degradation (tier: closed_loop)
- Examples generated: 1
- Intended tools: `nwdafget_nwdaf_analytics`, `tmf621createTroubleTicket`, `tmf628listMeasurementCollectionJob`, `tmf628retrieveTrackingRecord`, `tmf642listAlarm`
- Tools actually called: `tmf642listAlarm` (1), `tmf628listMeasurementCollectionJob` (1), `nwdafget_nwdaf_analytics` (1), `tmf628retrieveTrackingRecord` (1), `tmf621createTroubleTicket` (1)

### multiturn_alarm_ticket_followup (tier: multi_turn)
- Examples generated: 2
- Intended tools: `tmf621createTroubleTicket`, `tmf642listAlarm`, `tmf642retrieveAlarm`
- Tools actually called: `tmf642retrieveAlarm` (2), `tmf621createTroubleTicket` (2)
- Intended but never called in this scenario: `tmf642listAlarm`

### multiturn_analytics_interface_followup (tier: multi_turn)
- Examples generated: 5
- Intended tools: `nwdafget_nwdaf_analytics`, `telecomshow_interface_detail`, `telecomshow_interfaces`
- Tools actually called: `telecomshow_interfaces` (5), `nwdafget_nwdaf_analytics` (5)
- Intended but never called in this scenario: `telecomshow_interface_detail`

### parallel_alarms_and_tickets (tier: parallel)
- Examples generated: 20
- Intended tools: `tmf621listTroubleTicket`, `tmf642listAlarm`
- Tools actually called: `tmf621listTroubleTicket` (20), `tmf642listAlarm` (20)

### parallel_analytics_and_interfaces (tier: parallel)
- Examples generated: 20
- Intended tools: `nwdafget_nwdaf_analytics`, `telecomshow_interfaces`
- Tools actually called: `nwdafget_nwdaf_analytics` (20), `telecomshow_interfaces` (20), `telecomnetconf_get_operational` (4), `telecomrun_command` (25), `telecomlist_device_capabilities` (3), `telecomrun_vendor_operation` (3)

### parallel_location_and_analytics (tier: parallel)
- Examples generated: 19
- Intended tools: `camaraverify_location`, `nwdafget_nwdaf_analytics`
- Tools actually called: `camaraverify_location` (19), `nwdafget_nwdaf_analytics` (20)

### parallel_perf_jobs_and_alarms (tier: parallel)
- Examples generated: 2
- Intended tools: `tmf628listMeasurementCollectionJob`, `tmf642listAlarm`
- Tools actually called: `telecomlist_devices` (1), `tmf642listAlarm` (2), `tmf628listMeasurementCollectionJob` (2)

### sequential_alarm_to_analytics (tier: sequential)
- Examples generated: 20
- Intended tools: `nwdafget_nwdaf_analytics`, `tmf642listAlarm`
- Tools actually called: `tmf642listAlarm` (20), `nwdafget_nwdaf_analytics` (23)

### sequential_interfaces_to_detail (tier: sequential)
- Examples generated: 19
- Intended tools: `telecomshow_interface_detail`, `telecomshow_interfaces`
- Tools actually called: `telecomshow_interfaces` (19), `telecomshow_interface_detail` (37), `telecomrun_command` (53)

### sequential_perf_job_to_tracking (tier: sequential)
- Examples generated: 6
- Intended tools: `tmf628listMeasurementCollectionJob`, `tmf628retrieveTrackingRecord`
- Tools actually called: `tmf628listMeasurementCollectionJob` (6), `tmf628retrieveTrackingRecord` (6)

### single_check_alarms (tier: single_tool)
- Examples generated: 51
- Intended tools: `tmf642listAlarm`
- Tools actually called: `tmf642listAlarm` (51)

### single_check_alarms_critical (tier: single_tool)
- Examples generated: 19
- Intended tools: `tmf642listAlarm`
- Tools actually called: `tmf642listAlarm` (19)

### single_check_alarms_major (tier: single_tool)
- Examples generated: 19
- Intended tools: `tmf642listAlarm`
- Tools actually called: `tmf642listAlarm` (19)

### single_check_alarms_minor (tier: single_tool)
- Examples generated: 19
- Intended tools: `tmf642listAlarm`
- Tools actually called: `tmf642listAlarm` (21)

### single_check_alarms_warning (tier: single_tool)
- Examples generated: 19
- Intended tools: `tmf642listAlarm`
- Tools actually called: `tmf642listAlarm` (19)

### single_create_trouble_ticket (tier: single_tool)
- Examples generated: 1
- Intended tools: `tmf621createTroubleTicket`
- Tools actually called: `tmf621createTroubleTicket` (2)

### single_create_trouble_ticket_hardware (tier: single_tool)
- Examples generated: 4
- Intended tools: `tmf621createTroubleTicket`
- Tools actually called: `tmf621createTroubleTicket` (8)

### single_create_trouble_ticket_network (tier: single_tool)
- Examples generated: 1
- Intended tools: `tmf621createTroubleTicket`
- Tools actually called: `tmf621createTroubleTicket` (1), `tmf621patchTroubleTicket` (1)

### single_create_trouble_ticket_security (tier: single_tool)
- Examples generated: 5
- Intended tools: `tmf621createTroubleTicket`
- Tools actually called: `tmf621createTroubleTicket` (10), `tmf621patchTroubleTicket` (2)

### single_create_trouble_ticket_software (tier: single_tool)
- Examples generated: 5
- Intended tools: `tmf621createTroubleTicket`
- Tools actually called: `tmf621createTroubleTicket` (10), `tmf621patchTroubleTicket` (3)

### single_get_nwdaf_analytics (tier: single_tool)
- Examples generated: 2
- Intended tools: `nwdafget_nwdaf_analytics`
- Tools actually called: `nwdafget_nwdaf_analytics` (4)

### single_get_nwdaf_analytics_NF_LOAD (tier: single_tool)
- Examples generated: 2
- Intended tools: `nwdafget_nwdaf_analytics`
- Tools actually called: `nwdafget_nwdaf_analytics` (4)

### single_list_performance_jobs (tier: single_tool)
- Examples generated: 3
- Intended tools: `tmf628listMeasurementCollectionJob`
- Tools actually called: `tmf628listMeasurementCollectionJob` (6)

### single_show_bgp_summary_router-edge-01 (tier: single_tool)
- Examples generated: 1
- Intended tools: `telecomshow_bgp_summary`
- Tools actually called: `telecomshow_bgp_summary` (2), `telecomparallel_health_check` (1)

### single_show_bgp_summary_router-lab-01 (tier: single_tool)
- Examples generated: 2
- Intended tools: `telecomshow_bgp_summary`
- Tools actually called: `telecomshow_bgp_summary` (4), `telecomlist_device_capabilities` (4), `telecomrun_command` (44)

### single_show_interfaces_router-lab-01 (tier: single_tool)
- Examples generated: 13
- Intended tools: `telecomshow_interfaces`
- Tools actually called: `telecomparallel_operation` (8), `telecomshow_interfaces` (26), `telecomrun_command` (27)

### single_show_interfaces_switch-core-01 (tier: single_tool)
- Examples generated: 10
- Intended tools: `telecomshow_interfaces`
- Tools actually called: `telecomparallel_operation` (7), `telecomshow_interfaces` (20), `telecomrun_command` (20)

### single_verify_device_location (tier: single_tool)
- Examples generated: 18
- Intended tools: `camaraverify_location`
- Tools actually called: `camaraverify_location` (28), `camararetrieve_location` (17), `get_current_date` (1)

### single_verify_device_location_ue-001 (tier: single_tool)
- Examples generated: 13
- Intended tools: `camaraverify_location`
- Tools actually called: `camaraverify_location` (25), `camararetrieve_location` (12), `get_current_date` (1)

### single_verify_device_location_ue-002 (tier: single_tool)
- Examples generated: 18
- Intended tools: `camaraverify_location`
- Tools actually called: `camaraverify_location` (28), `camararetrieve_location` (16)

### single_verify_device_location_ue-003 (tier: single_tool)
- Examples generated: 16
- Intended tools: `camaraverify_location`
- Tools actually called: `camaraverify_location` (24), `camararetrieve_location` (10), `get_current_date` (2)
