#state emp
fdi_state_emp <- 
	open_dataset('/data/fdi/inward/emp_state') %>%
	filter(relase == "final", year ==2021) %>%
	select(year,quarter,bea_id,state_fips,emp) %>%
	collect() %>%
	pivot_wider(names_from = state_fips,
		    names_prefix = "emp_",
		    values_from =  emp,
		    values_fill = 0)

#overall emp
fdi_emp <-
	open_dataset('/data/fdi/inward/fdi') %>%
	filter(release == "final", year == 2012) %>%
	select(year, quarter,bea_id,emp,emp_oos) %>%
	collect() %>%
	left_join(fdi_state_emp, by =c ("year","quarter","bea_id"))