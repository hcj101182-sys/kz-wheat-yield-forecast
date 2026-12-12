/******************************************************************************
 * 哈萨克斯坦小麦估产：州级（oblast）年度特征提取 —— v2（按审稿意见修订）
 * Google Earth Engine Code Editor 脚本
 *
 * 和 v1（kz_wheat_features.js）相比的改动：
 *   1. NDVI 按 16 天合成期的“结束日期”归月，并用 SummaryQA 去掉云和雪（只保留 0 = 好、1 = 可用）。
 *      v1 按开始日期归月，6 月最后一期（6 月 26 日–7 月 11 日）会算进 6 月，带入 7 月的信息。
 *   2. 融雪日改为“2 月 1 日以后第一次连续 7 天雪水当量 < 5 mm 的第一天”，避免冬季短暂融化误判。
 *   3. 可选 ERA5_ONLY 模式：不用 MODIS，把年份延长到 1990–2025，用于积雪长序列检验。
 *   4. 另外导出 SMAP L4 的 4、5 月土壤水分（2015 年起），作为独立于 ERA5-Land 的土壤水数据。
 *
 * 用法：粘贴到 Code Editor，按需修改第 1 节参数，Run，然后在 Tasks 面板运行导出任务。
 * 输出：每行 = 一个州 × 一个收获年份。冬季特征按收获年份对齐（year = 2021 → 2020-11-01 至 2021-04-30）。
 * 所有空间平均都按耕地覆盖比例加权（Copernicus 全球土地覆盖 100 m，2019 年）。
 ******************************************************************************/


// ============================== 1. 参数 ==============================
var START_YEAR    = 2001;      // 第一个收获年份（ERA5_ONLY 模式下可设为 1990）
var END_YEAR      = 2025;      // 最后一个收获年份
var ERA5_ONLY     = false;     // true：只算 ERA5-Land 特征（积雪、土壤水、气象），不需要 MODIS
var SCALE         = 5000;      // 统计尺度（米）
var CROP_MIN_FRAC = 0.1;       // 像元中耕地占比低于此值时不参与平均
var SNOW_THR_M    = 0.005;     // 判定“有雪”的雪水当量阈值：5 mm（ERA5 单位为米）
var MELT_RUN_DAYS = 7;         // 融雪日要求连续无雪的天数
var NDVI_QA_MAX   = 1;         // MOD13Q1 SummaryQA：0 好，1 可用，2 雪/冰，3 云

var REGION_NAMES  = ['Akmolinskaya', 'Kustanayskaya', 'Severo-kazachstanskaya'];

var EXPORT_FOLDER = 'kz_wheat';
var EXPORT_NAME   = 'kz_oblast_features_v2_' + (ERA5_ONLY ? 'era5only_' : '') + START_YEAR + '_' + END_YEAR;

var MON = {4: 'apr', 5: 'may', 6: 'jun', 7: 'jul', 8: 'aug'};


// ============================== 2. 行政区 ==============================
var regions = ee.FeatureCollection('FAO/GAUL/2015/level1')
  .filter(ee.Filter.eq('ADM0_NAME', 'Kazakhstan'))
  .filter(ee.Filter.inList('ADM1_NAME', REGION_NAMES))
  .select(['ADM1_NAME', 'ADM1_CODE']);


// ============================== 3. 耕地权重 ==============================
var cropFrac = ee.Image('COPERNICUS/Landcover/100m/Proba-V-C3/Global/2019')
  .select('crops-coverfraction').divide(100).rename('crop_frac');
var cropWeight = cropFrac.updateMask(cropFrac.gte(CROP_MIN_FRAC));


// ============================== 4. 数据源 ==============================
var era5  = ee.ImageCollection('ECMWF/ERA5_LAND/DAILY_AGGR');
var mod10 = ee.ImageCollection('MODIS/061/MOD10A2').select('Maximum_Snow_Extent');
var mod13 = ee.ImageCollection('MODIS/061/MOD13Q1').select(['NDVI', 'SummaryQA']);
var smap  = ee.ImageCollection('NASA/SMAP/SPL4SMGP/008');               // 3 小时，9 km，2015-03-31 起

function monthStart(y, m) { return ee.Date.fromYMD(y, m, 1); }


// ---- 4.1 冬季积雪 ----
// melt_doy：2 月 1 日以后第一次出现连续 MELT_RUN_DAYS 天 SWE < 5 mm 时，这段无雪期的第一天（年积日）
function meltDoyPersistent(y) {
  var days = era5.filterDate(monthStart(y, 2), monthStart(y, 7))
    .select('snow_depth_water_equivalent').sort('system:time_start');
  var init = ee.Image.constant([0, 999]).toFloat().rename(['run', 'melt']);
  var out = ee.Image(days.iterate(function (img, prev) {
    img = ee.Image(img); prev = ee.Image(prev);
    var doy = ee.Number(img.date().getRelative('day', 'year')).add(1);
    var free = img.lt(SNOW_THR_M);
    var run = prev.select('run').add(1).multiply(free);
    var found = run.eq(MELT_RUN_DAYS).and(prev.select('melt').eq(999));
    var melt = prev.select('melt').where(found, ee.Image.constant(doy.subtract(MELT_RUN_DAYS - 1)));
    return run.toFloat().rename('run').addBands(melt.toFloat().rename('melt'));
  }, init));
  return out.select('melt').rename('melt_doy');
}

function winterFeatures(y) {
  var start = ee.Date.fromYMD(y.subtract(1), 11, 1);
  var end   = ee.Date.fromYMD(y, 5, 1);
  var swe = era5.filterDate(start, end).select('snow_depth_water_equivalent');
  var sweMax = swe.max().multiply(1000).rename('swe_max_mm');
  var sweSum = swe.sum().multiply(1000).rename('swe_sum_mmday');
  var sweMar = era5.filterDate(monthStart(y, 3), monthStart(y, 4))
    .select('snow_depth_water_equivalent').mean().multiply(1000).rename('swe_mar_mm');
  var snowDays = era5.filterDate(monthStart(y, 3), monthStart(y, 6))
    .select('snow_depth_water_equivalent')
    .map(function (img) { return img.gt(SNOW_THR_M); })
    .sum().rename('snow_days_mar_may');
  var imgs = [sweMax, sweSum, sweMar, snowDays, meltDoyPersistent(y)];
  if (!ERA5_ONLY) {
    var modis = mod10.filterDate(start, end).map(function (img) {
      var snow  = img.eq(200);
      var valid = img.eq(25).or(snow);
      return snow.rename('snow').addBands(valid.rename('valid')).toFloat();
    }).sum();
    imgs.push(modis.select('snow').divide(modis.select('valid')).rename('modis_snow_frac'));
  }
  return ee.Image.cat(imgs);
}


// ---- 4.2 春季土壤水分（ERA5-Land，4、5 月平均，m³/m³）----
function springSoil(y) {
  var bands = ['volumetric_soil_water_layer_1', 'volumetric_soil_water_layer_2', 'volumetric_soil_water_layer_3'];
  return ee.Image.cat([4, 5].map(function (m) {
    var s = monthStart(y, m);
    return era5.filterDate(s, s.advance(1, 'month')).select(bands).mean()
      .rename(['sm1_' + MON[m], 'sm2_' + MON[m], 'sm3_' + MON[m]]);
  }));
}


// ---- 4.3 逐月气象（4–8 月）----
function weatherMonth(y, m) {
  var s = monthStart(y, m);
  var d = era5.filterDate(s, s.advance(1, 'month'));
  var tag = MON[m];
  var prcp  = d.select('total_precipitation_sum').sum().multiply(1000).rename('prcp_' + tag);
  var tmax  = d.select('temperature_2m_max').mean().subtract(273.15).rename('tmax_' + tag);
  var tmean = d.select('temperature_2m').mean().subtract(273.15).rename('tmean_' + tag);
  var gdd   = d.select('temperature_2m')
    .map(function (img) { return img.subtract(273.15).max(0); }).sum().rename('gdd0_' + tag);
  var hot   = d.select('temperature_2m_max')
    .map(function (img) { return img.gt(273.15 + 30); }).sum().rename('hotdays30_' + tag);
  return ee.Image.cat([prcp, tmax, tmean, gdd, hot]);
}


// ---- 4.4 NDVI：按合成期结束日期归月 + QA 掩膜 ----
// MOD13Q1 每期覆盖开始日起 16 天。合成期结束日 = 开始日 + 15 天。
// 归入 m 月的条件：结束日落在 m 月内，即开始日 ∈ [m 月 1 日 − 15 天, 下月 1 日 − 15 天)。
// 这样 m 月底的预报不会用到任何延伸进下个月的合成期。
function ndviClean(img) {
  return img.select('NDVI').updateMask(img.select('SummaryQA').lte(NDVI_QA_MAX)).multiply(0.0001);
}
function ndviByEnd(s, e) {
  return mod13.filterDate(s.advance(-15, 'day'), e.advance(-15, 'day')).map(ndviClean);
}
function ndviMonth(y, m) {
  var s = monthStart(y, m);
  return ndviByEnd(s, s.advance(1, 'month')).mean().rename('ndvi_' + MON[m]);
}
function ndviMax(y) {
  return ndviByEnd(monthStart(y, 5), monthStart(y, 9)).max().rename('ndvi_max_may_aug');
}


// ---- 4.5 SMAP L4 土壤水分（独立于 ERA5-Land），4、5 月平均 ----
function smapSpring(y) {
  return ee.Image.cat([4, 5].map(function (m) {
    var s = monthStart(y, m);
    return smap.filterDate(s, s.advance(1, 'month')).select(['sm_surface', 'sm_rootzone']).mean()
      .rename(['smap_surf_' + MON[m], 'smap_root_' + MON[m]]);
  }));
}


// ============================== 5. 组装并按州统计 ==============================
function yearImage(y) {
  y = ee.Number(y);
  var imgs = [winterFeatures(y), springSoil(y)];
  [4, 5, 6, 7, 8].forEach(function (m) { imgs.push(weatherMonth(y, m)); });
  if (!ERA5_ONLY) {
    [5, 6, 7, 8].forEach(function (m) { imgs.push(ndviMonth(y, m)); });
    imgs.push(ndviMax(y));
  }
  return ee.Image.cat(imgs).updateMask(cropWeight);
}

function statsFor(years, imageFn) {
  return ee.FeatureCollection(ee.List(years).map(function (y) {
    return imageFn(ee.Number(y)).updateMask(cropWeight).reduceRegions({
      collection: regions, reducer: ee.Reducer.mean(), scale: SCALE, crs: 'EPSG:4326', tileScale: 8
    }).map(function (f) { return f.set('year', ee.Number(y).toInt()).setGeometry(null); });
  })).flatten();
}

var table = statsFor(ee.List.sequence(START_YEAR, END_YEAR), yearImage);
var smapTable = statsFor(ee.List.sequence(2015, END_YEAR), smapSpring);


// ============================== 6. 导出 ==============================
Export.table.toDrive({collection: table, description: EXPORT_NAME, folder: EXPORT_FOLDER, fileFormat: 'CSV'});
Export.table.toDrive({collection: smapTable, description: 'kz_oblast_smap_2015_' + END_YEAR,
                      folder: EXPORT_FOLDER, fileFormat: 'CSV'});
