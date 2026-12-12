# Situación problema parte 2: análisis de la base de clientes de un banco
# Proyecto en equipo (6 integrantes), Tecnológico de Monterrey, 2025
# Coloca los archivos de datos en la carpeta data/ antes de correr el script.


#instalar las librerias
install.packages("readxl")
install.packages("writexl")
install.packages("tidyverse")

library(readxl)
library(writexl)
library(tidyverse)

### PRIMER PUNTO

# elegir los files para las bases de datos e importarlos pa modificarlos

bd_banco_v1 <- read_excel(path = "data/bd_banco_v1.xlsx",
  sheet = "Clientes",
  col_names = TRUE,
  col_types = c("numeric", "text", "logical", "date", "numeric", "numeric", "logical", "logical")
)

bd_banco_v2 <- read_excel(
  path = "data/bd_banco_v2.xlsx",
  sheet = "Hoja1",
  col_names = TRUE,
  col_types = c("numeric", "logical", "text", "numeric", "numeric", "numeric", "numeric"),
  na = "-"
)

#ver un glimpse de las bases
glimpse(bd_banco_v1)
glimpse(bd_banco_v2)

#creamos la base completa con un lef_join con ambas bases y hacemos un excel 
bd_banco_completa <- left_join(bd_banco_v1, bd_banco_v2, by = "id_cliente")
write_xlsx(bd_banco_completa, "bd_banco_completa.xlsx")
bd_banco_completa
#sacamos algunos datos y variables de la base completa
head(bd_banco_completa)     # Primeras filas
tail(bd_banco_completa)     # Últimas filas
nrow(bd_banco_completa)     # Número de registros
ncol(bd_banco_completa)     # Número de columnas
dim(bd_banco_completa)      # Dimensiones
colnames(bd_banco_completa) # Nombres de columnas
glimpse(bd_banco_completa)  # Tipos de variables

#renombramos variables 

bd_banco_completa <- bd_banco_completa %>%
  rename(
    Nombre = nombre,
    Ingreso = ing_men,
    Gasto_Enero = gto_tdc_ene,
    Gasto_Febrero = gto_tdc_feb
  )
bd_banco_completa

#aplicar filtros
bd_banco_completa %>%
  filter(Ingreso > 20000 & edad <= 25) %>%
  view()


#seleccionar columnas 
bd_banco_completa %>%
  select(id_cliente, Nombre, Ingreso, Gasto_Enero, Gasto_Febrero)

#aplicamos un mutate 
bd_banco_completa <- bd_banco_completa %>%
  mutate(Gasto_Promedio = (Gasto_Enero + Gasto_Febrero) / 2)
bd_banco_completa

#cambiamos en prod_tdc que cuando tenga valor 0 lo remplace por "No"
bd_banco_completa <- bd_banco_completa %>%
  mutate(prod_tdc = recode(prod_tdc, "0" = "No"))
view(bd_banco_completa)

#ahora hacemos una base limpia pa quitar inconsistencias y así
bd_banco_completa_limpia <-
  bd_banco_completa %>% 
  filter(!is.na(Ingreso)) %>%
  view()


# Por ejemplo, gente que en teoría no tiene TDC pero compró con ella
bd_banco_completa_limpia %>% 
  filter(pos_tdc == FALSE & (Gasto_Enero > 0 | Gasto_Febrero > 0)) 

# Eliminemos a estas personas de la base de datos...

bd_banco_completa_limpia <-
  bd_banco_completa_limpia %>% 
  filter(!(pos_tdc == FALSE & (Gasto_Enero > 0 | Gasto_Febrero > 0)))

#tenemos que cambiar el path de exportación del file 
write_xlsx(x = bd_banco_completa_limpia, 
           path = "data/bd_banco_completa_limpia.xlsx",
           col_names = TRUE)

#### SEGUNDO PUNTO
install.packages("scales")
library(scales)

bd_banco <- read_excel("data/bd_banco_completa_limpia.xlsx")
head(bd_banco)
colSums(is.na(bd_banco))
sum(duplicated(bd_banco))

# Verificar cuántos valores nulos hay por columna
colSums(is.na(bd_banco))

# Verificar si existen filas duplicadas
sum(duplicated(bd_banco))


bd_banco_limpia <- bd_banco %>%
  distinct() %>%  # elimina duplicados
  drop_na()       # elimina filas con NA

# Confirmar limpieza
colSums(is.na(bd_banco_limpia))
sum(duplicated(bd_banco_limpia))

# Resumen general de la base limpia
summary(bd_banco_limpia)


# Ordenar los clientes por ingreso mensual (de mayor a menor)
bd_banco_limpia %>%
  arrange(desc(Ingreso))

# Número de clientes por ciudad
bd_banco_limpia %>%
  group_by(edad) %>%
  summarize(Total_Clientes = n())

# Mostrar solo registros únicos por nombre (si hay duplicados)
bd_banco_limpia %>%
  distinct(Nombre, .keep_all = TRUE)

# Resumen estadístico por tipo de cuenta
bd_banco_limpia %>%
  group_by(pos_tdd) %>%
  summarize(
    Promedio_Ingreso = mean(Ingreso, na.rm = TRUE),
    Ingreso_Minimo = min(Ingreso, na.rm = TRUE),
    Ingreso_Maximo = max(Ingreso, na.rm = TRUE),
    Total_Clientes = n()
  )

# Correlación entre Edad e Ingreso Mensual
cor(bd_banco_limpia$edad, bd_banco_limpia$Ingreso)

# Visualizar correlación con gráfico de dispersión
ggplot(bd_banco_limpia, aes(x = edad, y = Ingreso)) +
  geom_point(color = "steelblue", alpha = 0.6) +
  geom_smooth(method = "lm", se = FALSE, color = "red") +
  scale_y_continuous(labels = dollar_format(prefix = "$", big.mark = ",")) +
  labs(
    title = "Correlación entre Edad e Ingreso Mensual",
    x = "Edad (años)",
    y = "Ingreso"
  )
# Modelo: Ingreso_Mensual ~ Edad
modelo_simple <- lm(Ingreso ~ edad, data = bd_banco_limpia)

# Resumen del modelo
summary(modelo_simple)

# Visualización de la línea de regresión
ggplot(bd_banco_limpia, aes(x = edad, y = Ingreso)) +
  geom_point(color = "darkgreen", alpha = 0.6) +
  geom_smooth(method = "lm", color = "red") +
  labs(
    title = "Regresión Lineal Simple: Ingreso vs Edad",
    x = "Edad",
    y = "Ingreso"
  )
# Modelo: Ingreso_Mensual explicado por Edad y Años_Con_Banco
modelo_multiple <- lm(Ingreso ~ edad + sexo, data = bd_banco_limpia)

# Resumen del modelo múltiple
summary(modelo_multiple)

write_xlsx(bd_banco_limpia, "BD_Banco_Completa_Limpia.xlsx")
