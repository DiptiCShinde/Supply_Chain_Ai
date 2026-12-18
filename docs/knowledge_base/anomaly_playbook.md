# Supply Chain Anomaly Response Playbook
- supplier_outage: Triggered when actual lead time exceeds 2x promised lead days. Action: expedite open POs and temporarily raise safety stock buffer.
- over_order: Triggered when an order exceeds 3x normal target stock. Action: HOLD new orders and flag for audit review.