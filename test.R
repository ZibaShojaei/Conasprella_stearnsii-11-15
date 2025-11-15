#############4_2 with shapefile greg said 

##10-26
##Exclude 2009-only project data
##removed correlated varaibles Greg said
##oversample the entire dataset first, create the new balanced dataframe, then do the train/test split and CV.
## As drew said
#exclude lat and long


# ========= PACKAGES =========

# === Load main R packages for data prep, modeling, and evaluation ===
# readr, dplyr, tidyr → data loading and cleaning
# recipes → preprocessing steps for modeling
# workflows → combine recipe + model into one workflow
# parsnip → define and train models (like XGBoost)
# dials, tune → parameter tuning and grid search
# yardstick → performance metrics (AUC, accuracy, etc.)
# rsample → data splitting and cross-validation
# themis → handle class imbalance (oversampling)
# parallel → speed up tuning with multiple cores
# tidymodels → loads the full modeling framework conveniently


# 0) PACKAGES AND SEED
#############################

library(readr)
library(dplyr)
library(tidyr)
library(recipes)
library(workflows)
library(parsnip)
library(dials)
library(tune)
library(yardstick)
library(rsample)
library(themis)
library(parallel)
library(tidymodels)
library(sf)
library(ggplot2)
library(vip)

set.seed(1876)


#############################
# 1) LOAD DATA AND BASIC CLEANING
#############################

DATA <- readr::read_csv(
  "Conasprella_stearnsii_1995-2023_oysterD_no2009.csv",
  na = c("NULL", "", "NA")
)

# fresh source_id
DATA <- DATA %>%
  select(-any_of("source_id")) %>%
  tibble::rowid_to_column("source_id")

# exclude 2009
DATA <- DATA %>% filter(as.numeric(Year) != 2009)

# presence absence
DATA <- DATA %>%
  mutate(cone_pa = ifelse(Conasprella.stearnsii > 0, 1, 0))

# treat G1_SAV1 as categorical
if ("G1_SAV1" %in% names(DATA)) {
  DATA$G1_SAV1 <- as.character(DATA$G1_SAV1)
}

# overwrite clean file
readr::write_csv(DATA, "Conasprella_stearnsii_1995-2023_oysterD_no2009.csv")


#############################
# 2) CLASSIFICATION: OVERSAMPLE AND SPLIT
#############################

DF_BASE <- DATA %>%
  dplyr::select(-Conasprella.stearnsii, -Latitude, -Longitude)

# oversample presences
presence_idx <- which(DF_BASE$cone_pa == 1)
pos_n <- sum(DF_BASE$cone_pa == 1)
neg_n <- sum(DF_BASE$cone_pa == 0)
add_n <- max(neg_n - pos_n, 0)

oversample_idx <- if (add_n > 0) {
  sample(presence_idx, size = add_n, replace = TRUE)
} else integer(0)

DF_OS <- dplyr::bind_rows(
  DF_BASE,
  DF_BASE %>% dplyr::slice(oversample_idx)
)

cat("Class balance after oversampling:\n")
print(table(DF_OS$cone_pa))

# grouped split
stopifnot("source_id" %in% names(DF_OS))
DF_OS$cone_pa <- factor(DF_OS$cone_pa, levels = c(1, 0))

SPL <- rsample::group_initial_split(
  DF_OS,
  prop  = 0.75,
  group = source_id,
  strata = cone_pa
)

TRN <- training(SPL)
TST <- testing(SPL)


#############################
# 3) CLASSIFICATION RECIPE
#############################

rec_cls <- recipe(cone_pa ~ ., data = TRN) %>%
  step_rm(any_of(c(
    "source_id",
    "Year",
    "Latitude",
    "Longitude",
    "Conasprella.stearnsii"
  ))) %>%
  step_zv(all_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

# for tuning, get predictor matrix
prep_tmp <- prep(rec_cls)
pred_mat <- bake(prep_tmp, new_data = NULL) %>%
  dplyr::select(-cone_pa)


#############################
# 4) XGBOOST CLASSIFICATION MODEL AND TUNING
#############################

xgb_spec_cls <- parsnip::boost_tree(
  trees = tune(), tree_depth = tune(), min_n = tune(),
  loss_reduction = tune(), mtry = tune(),
  sample_size = 0.8, learn_rate = 0.10
) %>%
  set_engine(
    "xgboost",
    eval_metric = "logloss",
    nthread = max(1, parallel::detectCores() - 1)
  ) %>%
  set_mode("classification")

xgb_grid_cls <- dials::grid_latin_hypercube(
  dials::trees(range = c(200, 600)),
  dials::tree_depth(range = c(2, 6)),
  dials::min_n(),
  dials::loss_reduction(),
  dials::finalize(dials::mtry(), pred_mat),
  size = 8
)

wf_cls <- workflow() %>%
  add_recipe(rec_cls) %>%
  add_model(xgb_spec_cls)

folds <- rsample::group_vfold_cv(
  TRN,
  group = source_id,
  v = 5,
  strata = cone_pa
)

tune_res <- tune::tune_grid(
  wf_cls,
  resamples = folds,
  grid      = xgb_grid_cls,
  control   = tune::control_grid(save_pred = FALSE, verbose = TRUE),
  metrics   = yardstick::metric_set(
    yardstick::roc_auc,
    yardstick::pr_auc,
    yardstick::accuracy
  )
)

best_params <- tune::select_best(tune_res, metric = "roc_auc")
print(best_params)


#############################
# 5) FINAL CLASSIFICATION FIT AND EVAL
#############################

final_wf <- tune::finalize_workflow(wf_cls, best_params)
fit_cls  <- parsnip::fit(final_wf, data = TRN)

pred_prob <- predict(fit_cls, TST, type = "prob")
pred_cls  <- predict(fit_cls, TST, type = "class")

eval_tbl <- dplyr::bind_cols(
  TST %>% dplyr::select(cone_pa),
  pred_prob,
  pred_cls
)


##check
auc_train <- roc_auc(bind_cols(TRN, predict(fit_cls, TRN, type="prob")),
                     truth = cone_pa, .pred_1)

auc_test <- roc_auc(eval_tbl, truth = cone_pa, .pred_1)
print(auc_train)
print(auc_test)
##end check

cat("\n=== TEST METRICS (classification) ===\n")
print(yardstick::roc_auc(eval_tbl, truth = cone_pa, .pred_1, event_level = "first"))
print(yardstick::pr_auc(eval_tbl,  truth = cone_pa, .pred_1, event_level = "first"))
print(yardstick::accuracy(eval_tbl, truth = cone_pa, .pred_class))
print(yardstick::conf_mat(eval_tbl, truth = cone_pa, estimate = .pred_class))

# confusion matrix heatmap
cm_cls <- yardstick::conf_mat(eval_tbl, truth = cone_pa, estimate = .pred_class)
cm_df  <- as.data.frame(cm_cls$table)
names(cm_df) <- c("truth", "prediction", "n")

ggplot(cm_df, aes(x = prediction, y = truth, fill = n)) +
  geom_tile() +
  geom_text(aes(label = n)) +
  labs(
    title = "Confusion Matrix (test)",
    x = "Predicted",
    y = "Truth",
    fill = "Count"
  ) +
  theme_minimal()

# variable importance
xgb_parsnip <- workflows::extract_fit_parsnip(fit_cls)
vip::vip(xgb_parsnip$fit, num_features = 20) +
  labs(title = "Top 20 variable importance (XGBoost classification)")

# save classification artifacts
saveRDS(fit_cls, file = "xgb_cls_final.rds")
readr::write_csv(
  dplyr::bind_cols(TST, pred_prob, pred_cls),
  "xgb_cls_test_predictions.csv"
)
cat("\nSaved: xgb_cls_final.rds, xgb_cls_test_predictions.csv\n")

# ROC and PR curves
roc_curve(eval_tbl, truth = cone_pa, .pred_1, event_level = "first") %>%
  autoplot() + labs(title = "ROC curve (XGBoost classification)")

pr_curve(eval_tbl, truth = cone_pa, .pred_1, event_level = "first") %>%
  autoplot() + labs(title = "Precision recall curve (XGBoost classification)")



#############################
# 6) REGRESSION MODEL (OPTIONAL BUT KEPT)
#############################

DF_REG <- DATA %>%
  dplyr::select(-cone_pa, -Latitude, -Longitude)

DF_REG$Conasprella.stearnsii <- suppressWarnings(
  as.numeric(DF_REG$Conasprella.stearnsii)
)

DF_REG <- DF_REG %>%
  dplyr::mutate(key = paste0(source_id, "__", Year))

train_keys <- sample(
  unique(DF_REG$key),
  size = floor(0.75 * dplyr::n_distinct(DF_REG$key))
)

TRN_REG <- DF_REG %>% dplyr::filter(key %in% train_keys)
TST_REG <- DF_REG %>% dplyr::filter(!key %in% train_keys)

cat("TRN_REG rows:", nrow(TRN_REG), " TST_REG rows:", nrow(TST_REG), "\n")

rec_reg <- recipe(Conasprella.stearnsii ~ ., data = TRN_REG) %>%
  step_rm(any_of(c("source_id", "Year", "key"))) %>%
  step_zv(all_predictors()) %>%
  step_impute_median(all_numeric_predictors()) %>%
  step_string2factor(all_nominal_predictors()) %>%
  step_novel(all_nominal_predictors()) %>%
  step_unknown(all_nominal_predictors()) %>%
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

prep_tmp_reg <- prep(rec_reg)
pred_mat_reg <- bake(prep_tmp_reg, new_data = NULL) %>%
  dplyr::select(-Conasprella.stearnsii)

xgb_spec_reg <- parsnip::boost_tree(
  trees = tune(), tree_depth = tune(), min_n = tune(),
  loss_reduction = tune(), mtry = tune(),
  sample_size = 0.8, learn_rate = 0.10
) %>%
  set_engine(
    "xgboost",
    eval_metric = "rmse",
    nthread = max(1, parallel::detectCores() - 1)
  ) %>%
  set_mode("regression")

xgb_grid_reg <- dials::grid_latin_hypercube(
  dials::trees(range = c(300, 2000)),
  dials::tree_depth(range = c(2, 3)),
  dials::min_n(range = c(20, 60)),
  dials::loss_reduction(range = c(1, 10)),
  dials::finalize(dials::mtry(), pred_mat_reg),
  size = 12
)

wf_reg <- workflow() %>%
  add_recipe(rec_reg) %>%
  add_model(xgb_spec_reg)

folds_reg <- rsample::vfold_cv(TRN_REG, v = 5)

tune_res_reg <- tune::tune_grid(
  wf_reg,
  resamples = folds_reg,
  grid      = xgb_grid_reg,
  control   = tune::control_grid(save_pred = FALSE, verbose = TRUE),
  metrics   = yardstick::metric_set(
    yardstick::rmse,
    yardstick::mae,
    yardstick::rsq
  )
)

best_params_reg <- tune::select_best(tune_res_reg, metric = "rmse")
print(best_params_reg)

final_wf_reg <- tune::finalize_workflow(wf_reg, best_params_reg)
fit_reg <- parsnip::fit(final_wf_reg, data = TRN_REG)

pred_reg <- predict(fit_reg, TST_REG) %>%
  dplyr::bind_cols(TST_REG %>% dplyr::select(Conasprella.stearnsii))

names(pred_reg) <- c(".pred", "truth")

cat("\n=== TEST METRICS (regression) ===\n")
print(yardstick::rmse(pred_reg, truth = truth, estimate = .pred))
print(yardstick::mae(pred_reg,  truth = truth, estimate = .pred))
print(yardstick::rsq(pred_reg,  truth = truth, estimate = .pred))

saveRDS(fit_reg, "xgb_reg_final.rds")
readr::write_csv(
  dplyr::bind_cols(TST_REG, .pred = pred_reg$.pred),
  "xgb_reg_test_predictions.csv"
)
cat("\nSaved: xgb_reg_final.rds, xgb_reg_test_predictions.csv\n")


############# STUDY AREA (USE YOUR SHAPEFILE) #############

library(sf)

# 1. Load shapefile and fix CRS
study_area <- st_read("study_area_bay_water.shp")
st_crs(study_area) <- 4326          # IMPORTANT FIX

# 2. Make valid geometry
study_area <- st_make_valid(study_area)

# 3. UTM version for IDW + predictions
study_area_utm <- st_transform(study_area, 32617)
saveRDS(study_area_utm, "study_area_utm.rds")

# 4. WGS84 version for final maps
study_area_wgs <- st_transform(study_area, 4326)
saveRDS(study_area_wgs, "study_area_wgs.rds")

# 5. Quick plot
plot(st_geometry(study_area_wgs), col = NA, border = "red", main = "Study Area Boundary")

sa <- st_read("study_area_bay_water.shp")
st_crs(sa)
st_bbox(sa)

terra::ext(terra::vect(study_area_utm))




#############################
# 8) PREDICTOR RASTER STACK (IDW)
#############################

library(terra)
library(gstat)
library(sp)

DATA_grid <- readr::read_csv(
  "Conasprella_stearnsii_1995-2023_oysterD_no2009.csv",
  na = c("NULL", "", "NA")
) %>%
  data.frame()

study_area <- st_read("study_area_bay_water.shp") %>%
  st_make_valid()

# drop target and coords and id like in classification
drops <- c(
  "Conasprella.stearnsii",
  "cone_pa",
  "Latitude",
  "Longitude",
  "source_id",
  "Year",
  "StationNumber"
)

preds <- DATA_grid %>%
  dplyr::select(-any_of(drops))

# numeric predictors only (G1_SAV1 will be added later by nearest neighbor)
num_vars <- names(preds)[sapply(preds, is.numeric)]

# project study area and points to UTM
sa_m <- st_transform(study_area, 32617)
pts_m <- st_as_sf(
  DATA_grid,
  coords = c("Longitude", "Latitude"),
  crs = 4326
) %>%
  st_transform(32617)

# template raster in UTM
tmpl <- rast(
  ext(vect(study_area_utm)),
  resolution = 50,
  crs = crs(vect(study_area_utm))
)


# IDW helper
idw_raster <- function(var, pts, tmpl, sa_m, DATA_grid){
  
  ok <- is.finite(DATA_grid[[var]])
  if (sum(ok) < 3) return(NULL)
  
  sp_pts <- try(as(pts[ok, ], "Spatial"), silent = TRUE)
  if (inherits(sp_pts, "try-error")) return(NULL)
  
  sp_pts$val <- DATA_grid[[var]][ok]
  
  gs <- gstat::gstat(
    formula = val ~ 1,
    data = sp_pts,
    nmax = 12,
    set = list(idp = 2)
  )
  
  grd_xy <- terra::xyFromCell(tmpl, 1:terra::ncell(tmpl))
  grd_df <- data.frame(x = grd_xy[,1], y = grd_xy[,2])
  
  coordinates(grd_df) <- ~ x + y
  gridded(grd_df) <- TRUE
  
  proj4string(grd_df) <- proj4string(sp_pts)
  
  pred <- try(predict(gs, grd_df), silent = TRUE)
  if (inherits(pred, "try-error")) return(NULL)
  
  out <- try(rast(pred["var1.pred"]), silent = TRUE)
  if (inherits(out, "try-error")) return(NULL)
  
  names(out) <- var
  return(out)
}


pred_stack <- terra::rast("predictor_stack.tif")

sa_v <- terra::vect(study_area_utm)

pred_stack <- terra::mask(pred_stack, sa_v)



##this takes a lot to run!!

rast_list <- lapply(num_vars, idw_raster,
                    pts = pts_m,
                    tmpl = tmpl,
                    sa_m = study_area_utm,
                    DATA_grid = DATA_grid)


rast_list <- rast_list[!sapply(rast_list, is.null)]

pred_stack <- rast(rast_list)
pred_stack <- terra::mask(pred_stack, vect(study_area_utm))


writeRaster(pred_stack, "predictor_stack.tif", overwrite = TRUE)

print(pred_stack)
names(pred_stack)
plot(pred_stack[[1]])
plot(vect(sa_m), add = TRUE, col = NA, lwd = 2)


pred_df <- as.data.frame(pred_stack, xy = TRUE, na.rm = TRUE)
saveRDS(pred_df, "predictor_grid_df.rds")


#check

plot(pred_stack[[1]], main="Check raster continuity")

summary(values(pred_stack[[1]]))

#############################
# 9) GRID DATAFRAME FROM RASTER
#############################

pred_stack <- pred_stack     # use the one you already created


pred_df <- as.data.frame(pred_stack, xy = TRUE, na.rm = TRUE)
glimpse(pred_df)

saveRDS(pred_df, "predictor_grid_df.rds")


#############################
# 10) ADD G1_SAV1 BY NEAREST NEIGHBOR
#############################

pred_df <- readRDS("predictor_grid_df.rds")

# categorical source
cats <- DATA_grid[, c("Longitude", "Latitude", "G1_SAV1")]
cats <- cats[!is.na(cats$G1_SAV1), ]
cats$G1_SAV1 <- as.character(cats$G1_SAV1)

pts_cat <- st_as_sf(
  cats,
  coords = c("Longitude", "Latitude"),
  crs = 4326
) %>%
  st_transform(32617)

grid_sf <- st_as_sf(pred_df, coords = c("x", "y"), crs = 32617)

nn <- st_nearest_feature(grid_sf, pts_cat)
pred_cats <- st_drop_geometry(pts_cat[nn, "G1_SAV1"])

pred_full <- cbind(
  x = st_coordinates(grid_sf)[, 1],
  y = st_coordinates(grid_sf)[, 2],
  pred_df[, !(names(pred_df) %in% c("x", "y"))],
  G1_SAV1 = pred_cats$G1_SAV1
)

pred_full$G1_SAV1[is.na(pred_full$G1_SAV1)] <- "Unknown"
pred_full$G1_SAV1 <- as.character(pred_full$G1_SAV1)

saveRDS(pred_full, "predictor_grid_with_cats.rds")
head(pred_full)


#############################
# 11) PREDICT PROBABILITIES ON GRID
#############################

pred_full <- readRDS("predictor_grid_with_cats.rds")

coords <- pred_full[, c("x", "y")]
X <- pred_full[, setdiff(names(pred_full), c("x", "y", "geometry"))]

# G1_SAV1 must be character; recipe will string2factor and dummy
if ("G1_SAV1" %in% names(X)) {
  X$G1_SAV1 <- as.character(X$G1_SAV1)
}

# load trained classification workflow
fit_cls <- readRDS("xgb_cls_final.rds")

X$source_id <- 1:nrow(X)
X$Year <- 9999

pred_probs <- predict(fit_cls, new_data = X, type = "prob")

pred_out <- cbind(coords, pred_probs)
saveRDS(pred_out, "xgb_prob_grid.rds")
head(pred_out)

# raster in UTM
r_prob <- rast(pred_out[, c("x", "y", ".pred_1")],
               type = "xyz",
               crs  = "EPSG:32617")

writeRaster(r_prob, "xgb_prob_map.tif", overwrite = TRUE)


#############################
# 12) FINAL MAP WITH COASTLINE
#############################

library(rnaturalearth)
library(rnaturalearthdata)
library(ggspatial)

r_prob <- rast("xgb_prob_map.tif")

# reproject to WGS84
r_prob_wgs <- terra::project(r_prob, "EPSG:4326", method = "bilinear")
names(r_prob_wgs) <- "prob_presence"

# detailed Florida outline from your shapefile folder
fl_outline <- st_read("Detailed_Florida_State_Boundary.shp") %>%
  st_make_valid() %>%
  st_transform(4326)

plot(
  r_prob_wgs,
  main = "Predicted habitat suitability",
  col = colorRampPalette(c("#313695", "#4575b4", "#74add1",
                           "#fdae61", "#f46d43", "#a50026"))(100),
  colNA = "gray90"
)
plot(st_geometry(fl_outline), add = TRUE, border = "black", lwd = 0.6)

#map with presence points 

# raster + coastline + presence points
pres <- DATA %>% filter(Conasprella.stearnsii > 0)
pres_sf <- st_as_sf(pres, coords = c("Longitude","Latitude"), crs = 4326)

plot(
  r_prob_wgs,
  main = "Prediction with presence points",
  col = colorRampPalette(c("#313695","#4575b4","#74add1",
                           "#fdae61","#f46d43","#a50026"))(100),
  colNA = "gray90"
)
plot(st_geometry(pres_sf), add = TRUE, pch = 20, col = "black", cex = 0.3)


#map with presence+ topography

library(ggplot2)
library(ggspatial)
library(sf)
library(terra)


r_prob_merc <- terra::project(r_prob_wgs, "EPSG:3857")
r_df <- as.data.frame(r_prob_merc, xy = TRUE, na.rm = TRUE)

ggplot() +
  annotation_map_tile(type = "cartolight", zoomin = -1) +
  
  geom_raster(data = r_df,
              aes(x = x, y = y, fill = prob_presence),
              alpha = 0.7) +
  
  scale_fill_gradientn(colors = c("#313695","#4575b4","#74add1",
                                  "#fdae61","#f46d43","#a50026")) +
  
  geom_sf(data = st_transform(fl_outline, 3857),
          color = "black", fill = NA, linewidth = 0.6) +
  
  geom_sf(data = st_transform(pres_sf, 3857),
          color = "black", size = 0.4) +
  
  coord_sf(xlim = c(bb["xmin"], bb["xmax"]),
           ylim = c(bb["ymin"], bb["ymax"]),
           expand = FALSE,
           crs = 3857) +
  theme_minimal()
