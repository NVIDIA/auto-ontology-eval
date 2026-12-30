-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
-- All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Apply once after base.sql on a fresh copy.
UPDATE invoices SET delivered = 'B' WHERE company = 'east' AND number = 1;
INSERT INTO invoices VALUES
    ('west', 1, 'A', 'A', 600),
    ('west', 4, 'C', 'C', 200);
INSERT INTO lines VALUES (4, 'east', 1), (5, 'west', 1), (6, 'east', 1);
