# Procurement & Reorder Policy
- Trigger a REORDER recommendation whenever inventory position (on_hand + on_order) falls at or below the Reorder Point (ROP).
- All AI-generated reorder quantities are strictly capped at 500 units per draft and require human approval (PENDING_APPROVAL).
- Round suggested order quantities up to the supplier Minimum Order Quantity (MOQ).