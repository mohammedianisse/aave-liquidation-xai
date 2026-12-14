-- =============================================================================
-- Aave V3 (Ethereum, Core market) events -> one clean table.
-- Run in the BigQuery console (location US, because the public data lives in US).
--
-- BEFORE YOU RUN: 1) replace YOUR_PROJECT.YOUR_DATASET below
--                 2) click "More > Query settings" or use the validator: it shows the bytes
--                    the query will scan. Check it is well under your free 1 TB/month.
--                    (crypto_ethereum.logs is big; the partition filter on block_timestamp
--                    limits the scan. If the estimate is too large, shrink the dates first.)
--
-- Output columns
--   event              supply | withdraw | borrow | repay | liquidation
--   block_timestamp, block_number, tx_hash, log_index
--   asset              reserve address (for liquidation: the DEBT asset that was repaid)
--   collateral_asset   liquidation only: the collateral asset that was seized
--   wallet             the position owner (onBehalfOf / user / liquidated user)
--   counterparty       the other address involved (caller, repayer, receiver, liquidator)
--   amount_raw         raw token units (divide by 10^decimals later); liquidation: debtToCover
--   collateral_amount_raw   liquidation only: liquidatedCollateralAmount
--
-- Aave V3 Pool (Ethereum Core market proxy): 0x87870bca3f3fd6335c3f4ce8392d69350b4fa4e2
-- Topic hashes were computed with keccak256 of the event signatures:
--   Supply(address,address,address,uint256,uint16)
--   Withdraw(address,address,address,uint256)
--   Borrow(address,address,address,uint256,uint8,uint256,uint16)
--   Repay(address,address,address,uint256,bool)
--   LiquidationCall(address,address,address,uint256,uint256,address,bool)
-- =============================================================================

CREATE TEMP FUNCTION hex_to_float(h STRING) RETURNS FLOAT64 LANGUAGE js AS r"""
  return h ? parseInt(h, 16) : null;   // exact enough for USD analytics; avoids INT64 overflow on 18-decimals tokens
""";

CREATE OR REPLACE TABLE `YOUR_PROJECT.YOUR_DATASET.aave_v3_eth_events`
PARTITION BY DATE(block_timestamp) AS
WITH raw AS (
  SELECT
    block_timestamp, block_number, transaction_hash AS tx_hash, log_index,
    topics[SAFE_OFFSET(0)] AS t0,
    topics[SAFE_OFFSET(1)] AS t1,
    topics[SAFE_OFFSET(2)] AS t2,
    topics[SAFE_OFFSET(3)] AS t3,
    SUBSTR(data, 3) AS d                                   -- data without the 0x prefix; 64 hex chars per 32-byte word
  FROM `bigquery-public-data.crypto_ethereum.logs`
  WHERE address = '0x87870bca3f3fd6335c3f4ce8392d69350b4fa4e2'
    AND block_timestamp >= TIMESTAMP('2022-12-01')         -- partition filter (market launched Jan 2023)
    AND topics[SAFE_OFFSET(0)] IN (
      '0x2b627736bca15cd5381dcf80b0bf11fd197d01a037c52b927a881a10fb73ba61',   -- Supply
      '0x3115d1449a7b732c986cba18244e897a450f61e1bb8d589cd2e69e6c8924f9f7',   -- Withdraw
      '0xb3d084820fb1a9decffb176436bd02558d15fac9b0ddfed8c465bc7359d7dce0',   -- Borrow
      '0xa534c8dbe71f871f9f3530e97a74601fea17b426cae02e1c5aee42c96c784051',   -- Repay
      '0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286'    -- LiquidationCall
    )
)
SELECT block_timestamp, block_number, tx_hash, log_index, event, asset, collateral_asset,
       wallet, counterparty, amount_raw, collateral_amount_raw
FROM (
  -- Supply(reserve idx, user, onBehalfOf idx, amount, referralCode idx): data = [user, amount]
  SELECT block_timestamp, block_number, tx_hash, log_index, 'supply' AS event,
         CONCAT('0x', SUBSTR(t1, 27)) AS asset, CAST(NULL AS STRING) AS collateral_asset,
         CONCAT('0x', SUBSTR(t2, 27)) AS wallet,                          -- onBehalfOf = position owner
         CONCAT('0x', SUBSTR(d, 25, 40)) AS counterparty,                 -- user = msg.sender (may be a gateway contract)
         hex_to_float(SUBSTR(d, 65, 64)) AS amount_raw, CAST(NULL AS FLOAT64) AS collateral_amount_raw
  FROM raw WHERE t0 = '0x2b627736bca15cd5381dcf80b0bf11fd197d01a037c52b927a881a10fb73ba61'
  UNION ALL
  -- Withdraw(reserve idx, user idx, to idx, amount): data = [amount]
  SELECT block_timestamp, block_number, tx_hash, log_index, 'withdraw',
         CONCAT('0x', SUBSTR(t1, 27)), NULL,
         CONCAT('0x', SUBSTR(t2, 27)),                                    -- user = collateral owner
         CONCAT('0x', SUBSTR(t3, 27)),                                    -- to = receiver
         hex_to_float(SUBSTR(d, 1, 64)), NULL
  FROM raw WHERE t0 = '0x3115d1449a7b732c986cba18244e897a450f61e1bb8d589cd2e69e6c8924f9f7'
  UNION ALL
  -- Borrow(reserve idx, user, onBehalfOf idx, amount, rateMode, rate, referralCode idx): data = [user, amount, mode, rate]
  SELECT block_timestamp, block_number, tx_hash, log_index, 'borrow',
         CONCAT('0x', SUBSTR(t1, 27)), NULL,
         CONCAT('0x', SUBSTR(t2, 27)),                                    -- onBehalfOf = who owes the debt
         CONCAT('0x', SUBSTR(d, 25, 40)),                                 -- user = caller who received the funds
         hex_to_float(SUBSTR(d, 65, 64)), NULL
  FROM raw WHERE t0 = '0xb3d084820fb1a9decffb176436bd02558d15fac9b0ddfed8c465bc7359d7dce0'
  UNION ALL
  -- Repay(reserve idx, user idx, repayer idx, amount, useATokens): data = [amount, useATokens]
  SELECT block_timestamp, block_number, tx_hash, log_index, 'repay',
         CONCAT('0x', SUBSTR(t1, 27)), NULL,
         CONCAT('0x', SUBSTR(t2, 27)),                                    -- user = debtor whose debt is repaid
         CONCAT('0x', SUBSTR(t3, 27)),                                    -- repayer = who paid
         hex_to_float(SUBSTR(d, 1, 64)), NULL
  FROM raw WHERE t0 = '0xa534c8dbe71f871f9f3530e97a74601fea17b426cae02e1c5aee42c96c784051'
  UNION ALL
  -- LiquidationCall(collateralAsset idx, debtAsset idx, user idx, debtToCover, liquidatedCollateralAmount, liquidator, receiveAToken)
  --   data = [debtToCover, liquidatedCollateralAmount, liquidator, receiveAToken]
  SELECT block_timestamp, block_number, tx_hash, log_index, 'liquidation',
         CONCAT('0x', SUBSTR(t2, 27)),                                    -- asset = debt asset repaid
         CONCAT('0x', SUBSTR(t1, 27)),                                    -- collateral asset seized
         CONCAT('0x', SUBSTR(t3, 27)),                                    -- user = the liquidated borrower
         CONCAT('0x', SUBSTR(d, 129 + 24, 40)),                           -- liquidator = 3rd word of data
         hex_to_float(SUBSTR(d, 1, 64)), hex_to_float(SUBSTR(d, 65, 64))
  FROM raw WHERE t0 = '0xe413a321e8681d831f4dbccbca790d2952b56f977908e45be37335533e005286'
);

-- =============================================================================
-- Query 2 (run after the table exists): token symbols and decimals for every asset seen.
-- Export the result as tokens.csv
-- =============================================================================
-- SELECT a.asset, ANY_VALUE(t.symbol) AS symbol, ANY_VALUE(SAFE_CAST(t.decimals AS INT64)) AS decimals
-- FROM (
--   SELECT DISTINCT asset FROM `YOUR_PROJECT.YOUR_DATASET.aave_v3_eth_events`
--   UNION DISTINCT
--   SELECT DISTINCT collateral_asset FROM `YOUR_PROJECT.YOUR_DATASET.aave_v3_eth_events` WHERE collateral_asset IS NOT NULL
-- ) a
-- LEFT JOIN `bigquery-public-data.crypto_ethereum.tokens` t ON t.address = a.asset
-- GROUP BY a.asset;
--
-- Export the events table as events.csv (or Parquet) through "Save results / Export to Google Drive or GCS".
